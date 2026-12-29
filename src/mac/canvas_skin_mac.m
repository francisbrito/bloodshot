#import "canvas_internal.h"
#import "../vendor/ui/mac/ui_types.h"
#include <stdlib.h>

#pragma GCC visibility push(hidden)

enum { BS_SKIN_MESHES = 1024, BS_SKIN_MAX_SIDE = 16384 };
enum { BS_SKIN_BONES = 65536, BS_SKIN_INSTANCES = 16384, BS_SKIN_RUNS = 4096, BS_SKIN_DEPTH_STEPS = 1 << 22 };

static_assert(sizeof(BsSkinRestVertex) == 28, "BsSkinRestVertex: size");
static_assert(sizeof(BsBone2x3) == 24, "BsBone2x3: size");
static_assert(sizeof(BsCharInstanceHeader) == 8, "BsCharInstanceHeader: size");

typedef struct {
    BsSkinMesh mesh;
    BsSkinRing ring;
    id<MTLTexture> target;
    id<MTLBuffer> readback;
    uint32_t bones_used;
    uint32_t chars[BS_SKIN_RING_SLOTS];
    float lo[2], hi[2];
    bool live;
} BsSkinEntry;

static BsSkinEntry g_skin[BS_SKIN_MESHES];

bool bs_skin_mesh_upload(BsSkinMesh *mesh, id<MTLDevice> device, id<MTLCommandQueue> queue,
                         const BsSkinRestVertex *verts, uint32_t vertex_count,
                         const uint32_t *opaque_indices, uint32_t opaque_index_count,
                         const uint32_t *blend_indices, uint32_t blend_index_count,
                         uint32_t max_part_z, char *err, size_t cap) {
    const uint32_t total_indices = opaque_index_count + blend_index_count;
    if (!mesh || !device || !queue || !verts || vertex_count == 0u || total_indices == 0u) {
        bs_err_set(err, cap, "invalid static rest-pose skin mesh upload arguments");
        return false;
    }
    const size_t v_bytes = (size_t)vertex_count * sizeof(BsSkinRestVertex);
    const size_t i_bytes = (size_t)total_indices * sizeof(uint32_t);
    id<MTLBuffer> v_stage = [device newBufferWithBytes:verts length:v_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> i_stage = [device newBufferWithLength:i_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> v_priv = [device newBufferWithLength:v_bytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> i_priv = [device newBufferWithLength:i_bytes options:MTLResourceStorageModePrivate];
    if (!v_stage || !i_stage || !v_priv || !i_priv) {
        bs_err_set(err, cap, "failed allocating static rest-pose skin mesh buffers");
        return false;
    }
    uint32_t *dst_idx = (uint32_t *)i_stage.contents;
    if (opaque_index_count > 0u) memcpy(dst_idx, opaque_indices, (size_t)opaque_index_count * sizeof(uint32_t));
    if (blend_index_count > 0u) memcpy(dst_idx + opaque_index_count, blend_indices, (size_t)blend_index_count * sizeof(uint32_t));

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (!blit) {
        bs_err_set(err, cap, "failed creating blit encoder for static skin mesh upload");
        return false;
    }
    [blit copyFromBuffer:v_stage sourceOffset:0 toBuffer:v_priv destinationOffset:0 size:v_bytes];
    [blit copyFromBuffer:i_stage sourceOffset:0 toBuffer:i_priv destinationOffset:0 size:i_bytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        bs_err_set_ns(err, cap, "static skin mesh blit upload failed", cb.error);
        return false;
    }
    mesh->vertex_buf = v_priv;
    mesh->index_buf = i_priv;
    mesh->vertex_count = vertex_count;
    mesh->opaque_index_count = opaque_index_count;
    mesh->blend_index_count = blend_index_count;
    mesh->max_part_z = max_part_z;
    return true;
}

bool bs_skin_ring_write(BsSkinRing *ring, id<MTLDevice> device,
                        const BsBone2x3 *bones, size_t bone_count,
                        const BsCharInstanceHeader *headers, size_t char_count,
                        uint32_t *out_slot, char *err, size_t cap) {
    if (!ring || !device || !bones || !headers || bone_count == 0u || char_count == 0u || !out_slot) {
        bs_err_set(err, cap, "invalid bone-palette ring write arguments");
        return false;
    }
    const size_t b_bytes = bone_count * sizeof(BsBone2x3);
    const size_t h_bytes = char_count * sizeof(BsCharInstanceHeader);
    if (b_bytes > ring->bone_cap || h_bytes > ring->header_cap) {
        const size_t new_b = b_bytes > ring->bone_cap ? b_bytes : ring->bone_cap;
        const size_t new_h = h_bytes > ring->header_cap ? h_bytes : ring->header_cap;
        id<MTLBuffer> bone_slots[BS_SKIN_RING_SLOTS] = {nil};
        id<MTLBuffer> header_slots[BS_SKIN_RING_SLOTS] = {nil};
        for (uint32_t s = 0; s < BS_SKIN_RING_SLOTS; ++s) {
            bone_slots[s] = [device newBufferWithLength:new_b options:MTLResourceStorageModeShared];
            header_slots[s] = [device newBufferWithLength:new_h options:MTLResourceStorageModeShared];
            if (!bone_slots[s] || !header_slots[s]) {
                bs_err_set(err, cap, "failed allocating 3-slot bone-palette ring buffer");
                return false;
            }
        }
        for (uint32_t s = 0; s < BS_SKIN_RING_SLOTS; ++s) {
            if (ring->bone_slots[s]) memcpy(bone_slots[s].contents, ring->bone_slots[s].contents, ring->bone_cap);
            if (ring->header_slots[s]) memcpy(header_slots[s].contents, ring->header_slots[s].contents, ring->header_cap);
            ring->bone_slots[s] = bone_slots[s];
            ring->header_slots[s] = header_slots[s];
        }
        ring->bone_cap = new_b;
        ring->header_cap = new_h;
    }
    const uint32_t slot = ring->slot_cursor % BS_SKIN_RING_SLOTS;
    ring->slot_cursor = (slot + 1u) % BS_SKIN_RING_SLOTS;
    memcpy(ring->bone_slots[slot].contents, bones, b_bytes);
    memcpy(ring->header_slots[slot].contents, headers, h_bytes);
    *out_slot = slot;
    return true;
}

static BsSkinEntry *skin_entry(uint64_t handle) {
    if (handle == 0u || handle > BS_SKIN_MESHES || !g_skin[handle - 1u].live) {
        bs_err_set(bs_cv_err, sizeof(bs_cv_err), "unknown skin mesh handle");
        return NULL;
    }
    return &g_skin[handle - 1u];
}

static uint64_t skin_upload_locked(const BsSkinRestVertex *verts, uint64_t nv,
                                   const uint32_t *opaque, uint64_t no,
                                   const uint32_t *blend, uint64_t nb, uint32_t max_part_z) {
    if (!verts || nv == 0u || nv > UINT32_MAX || no + nb == 0u || no + nb > UINT32_MAX || no % 3u || nb % 3u ||
        (no && !opaque) || (nb && !blend) || max_part_z > UINT16_MAX) {
        bs_err_set(bs_cv_err, sizeof(bs_cv_err), "invalid static rest-pose skin mesh upload arguments");
        return 0u;
    }
    for (uint64_t i = 0; i < no + nb; ++i) {
        if ((i < no ? opaque[i] : blend[i - no]) >= nv) {
            bs_err_set(bs_cv_err, sizeof(bs_cv_err), "skin mesh index out of range");
            return 0u;
        }
    }
    uint32_t bones_used = 1u;
    for (uint64_t i = 0; i < nv; ++i) {
        if (verts[i].part_z > max_part_z) {
            bs_err_set(bs_cv_err, sizeof(bs_cv_err), "skin vertex part_z exceeds max_part_z");
            return 0u;
        }
        for (unsigned k = 0; k < 4u; ++k) {
            if (verts[i].bone_weight[k] && verts[i].bone_idx[k] + 1u > bones_used)
                bones_used = verts[i].bone_idx[k] + 1u;
        }
    }
    for (uint32_t slot = 0; slot < BS_SKIN_MESHES; ++slot) {
        if (g_skin[slot].live) continue;
        BsSkinEntry *e = &g_skin[slot];
        *e = (BsSkinEntry){0};
        if (!bs_skin_mesh_upload(&e->mesh, bs_metal_device(), bs_metal_queue(), verts, (uint32_t)nv,
                                 opaque, (uint32_t)no, blend, (uint32_t)nb, max_part_z,
                                 bs_cv_err, sizeof(bs_cv_err))) return 0u;
        e->bones_used = bones_used;
        e->lo[0] = e->hi[0] = verts[0].pos_x;
        e->lo[1] = e->hi[1] = verts[0].pos_y;
        for (uint64_t i = 1; i < nv; ++i) {
            e->lo[0] = fminf(e->lo[0], verts[i].pos_x);
            e->lo[1] = fminf(e->lo[1], verts[i].pos_y);
            e->hi[0] = fmaxf(e->hi[0], verts[i].pos_x);
            e->hi[1] = fmaxf(e->hi[1], verts[i].pos_y);
        }
        e->live = true;
        return slot + 1u;
    }
    bs_err_set(bs_cv_err, sizeof(bs_cv_err), "too many live skin meshes");
    return 0u;
}

static uint64_t skin_write_locked(uint64_t handle, const BsBone2x3 *bones, uint64_t nb,
                                  const BsCharInstanceHeader *headers, uint64_t nc) {
    BsSkinEntry *e = skin_entry(handle);
    if (!e) return 0u;
    if (!bones || !headers || nb == 0u || nc == 0u || nc > UINT16_MAX) {
        bs_err_set(bs_cv_err, sizeof(bs_cv_err), "invalid bone-palette ring write arguments");
        return 0u;
    }
    for (uint64_t i = 0; i < nc; ++i) {
        if (nb < e->bones_used || headers[i].bone_offset > nb - e->bones_used) {
            bs_err_set(bs_cv_err, sizeof(bs_cv_err), "skin instance reads past the bone palette");
            return 0u;
        }
    }
    uint32_t slot = 0u;
    if (!bs_skin_ring_write(&e->ring, bs_metal_device(), bones, nb, headers, nc, &slot,
                            bs_cv_err, sizeof(bs_cv_err))) return 0u;
    e->chars[slot] = (uint32_t)nc;
    return slot + 1u;
}

static bool skin_draw_locked(uint64_t handle, uint64_t slot, uint32_t char_count, float boil_amp,
                             uint32_t w, uint32_t h, uint8_t *out, uint64_t len) {
    BsSkinEntry *e = skin_entry(handle);
    if (!e) return false;
    if (slot == 0u || slot > BS_SKIN_RING_SLOTS || char_count == 0u || char_count > e->chars[slot - 1u] ||
        w == 0u || h == 0u || w > BS_SKIN_MAX_SIDE || h > BS_SKIN_MAX_SIDE || !out ||
        len != (uint64_t)w * h * 4u || !isfinite(boil_amp)) {
        bs_err_set(bs_cv_err, sizeof(bs_cv_err), "invalid instanced skin encode arguments");
        return false;
    }
    id<MTLDevice> device = bs_metal_device();
    if (e->target.width != w || e->target.height != h) {
        e->target = bs_metal_texture(bs_canvas_format(BS_CANVAS_UI), w, h,
                                     MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, 1u);
        e->readback = [device newBufferWithLength:len options:MTLResourceStorageModeShared];
    }
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    if (!e->target || !e->readback || !cb) {
        e->target = nil;
        bs_err_set(bs_cv_err, sizeof(bs_cv_err), "failed allocating the instanced skin target");
        return false;
    }
    if (!bs_skin_encode(&e->mesh, &e->ring, (uint32_t)(slot - 1u), char_count, boil_amp, cb, e->target,
                        bs_cv_err, sizeof(bs_cv_err))) return false;
    id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "skin readback", bs_cv_err, sizeof(bs_cv_err));
    if (!blit) return false;
    [blit copyFromTexture:e->target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(w, h, 1) toBuffer:e->readback destinationOffset:0
   destinationBytesPerRow:(NSUInteger)w * 4u destinationBytesPerImage:len];
    [blit endEncoding];
    [cb commit];
    if (!bs_metal_wait(cb, "instanced skin draw failed", bs_cv_err, sizeof(bs_cv_err))) return false;
    memcpy(out, e->readback.contents, len);
    return true;
}

typedef struct {
    uint64_t mesh;
    uint32_t first_bone, bone_count;
    uint32_t first_instance, instance_count;
    float boil_amp;
    uint32_t pad;
    float x0, y0, x1, y1;
} BsSkinRun;
static_assert(sizeof(BsSkinRun) == 48, "BsSkinRun: size");

typedef struct {
    BsBone2x3 *bones;
    BsBone2x3 *scratch;
    BsCharInstanceHeader *instances;
    BsSkinRun *runs;
    uint64_t run_count;
} BsSkinStore;

static BsSkinStore g_queued[BS_COMP_MAX + 1];

static bool skin_store(BsSkinStore *s, const BsBone2x3 *bones, uint64_t nb,
                       const BsCharInstanceHeader *instances, uint64_t ni, const BsSkinRun *runs, uint64_t nr) {
    s->run_count = 0;
    if (nb > BS_SKIN_BONES || ni > BS_SKIN_INSTANCES || nr > BS_SKIN_RUNS ||
        (nb && !bones) || (ni && !instances) || (nr && !runs)) return false;
    for (uint64_t i = 0; i < nr; ++i) {
        const BsSkinRun *r = &runs[i];
        if (r->first_bone > nb || r->bone_count > nb - r->first_bone || r->first_instance > ni ||
            r->instance_count > ni - r->first_instance || !r->instance_count || !isfinite(r->boil_amp) ||
            !(r->x1 > r->x0) || !(r->y1 > r->y0)) return false;
    }
    if (!s->bones) s->bones = malloc(BS_SKIN_BONES * sizeof(*s->bones));
    if (!s->scratch) s->scratch = malloc(BS_SKIN_BONES * sizeof(*s->scratch));
    if (!s->instances) s->instances = malloc(BS_SKIN_INSTANCES * sizeof(*s->instances));
    if (!s->runs) s->runs = malloc(BS_SKIN_RUNS * sizeof(*s->runs));
    if (!s->bones || !s->scratch || !s->instances || !s->runs) return false;
    if (nb) memcpy(s->bones, bones, (size_t)nb * sizeof(*bones));
    if (ni) memcpy(s->instances, instances, (size_t)ni * sizeof(*instances));
    if (nr) memcpy(s->runs, runs, (size_t)nr * sizeof(*runs));
    s->run_count = nr;
    return true;
}

static uint32_t skin_clamp_px(float v, uint32_t side) {
    if (!(v > 0.0f)) return 0u;
    return v < (float)side ? (uint32_t)v : side;
}

bool bs_skin_prepare(uint32_t run, const TriInst *marker, float scale, uint32_t width, uint32_t height,
                     BsSkinDraw *out, char *err, size_t cap) {
    BsSkinStore *s = &g_queued[bs_cv_selected];
    if (run >= s->run_count) {
        bs_err_set(err, cap, "skin marker without queued skin draws");
        return false;
    }
    const BsSkinRun *r = &s->runs[run];
    if (r->mesh == 0u || r->mesh > BS_SKIN_MESHES || !g_skin[r->mesh - 1u].live) {
        bs_err_set(err, cap, "unknown skin mesh handle");
        return false;
    }
    const BsSkinEntry *e = &g_skin[r->mesh - 1u];
    const BsCharInstanceHeader *headers = s->instances + r->first_instance;
    uint32_t top_z = 0u;
    for (uint32_t i = 0; i < r->instance_count; ++i) {
        if (r->bone_count < e->bones_used || headers[i].bone_offset > r->bone_count - e->bones_used) {
            bs_err_set(err, cap, "skin instance reads past the bone palette");
            return false;
        }
        if (headers[i].base_z > top_z) top_z = headers[i].base_z;
    }
    const uint32_t stride = e->mesh.max_part_z + 1u;
    const uint64_t steps = (uint64_t)(top_z + 1u) * stride;
    if (steps > BS_SKIN_DEPTH_STEPS) {
        bs_err_set(err, cap, "skin draw exceeds the depth steps of one draw");
        return false;
    }
    const float w = r->x1 - r->x0, h = r->y1 - r->y0;
    const float ox = marker->a[0], oy = marker->a[1];
    const float xx = (marker->b[0] - ox) / w, xy = (marker->b[1] - oy) / w;
    const float yx = (marker->c[0] - ox) / h, yy = (marker->c[1] - oy) / h;
    BsBone2x3 *bones = s->scratch + r->first_bone;
    for (uint32_t i = 0; i < r->bone_count; ++i) {
        const BsBone2x3 b = s->bones[r->first_bone + i];
        const float dx = b.tx - r->x0, dy = b.ty - r->y0;
        bones[i] = (BsBone2x3){
            xx * b.m00 + yx * b.m10, xx * b.m01 + yx * b.m11, ox + xx * dx + yx * dy,
            xy * b.m00 + yy * b.m10, xy * b.m01 + yy * b.m11, oy + xy * dx + yy * dy,
        };
    }
    float lo_x = INFINITY, lo_y = INFINITY, hi_x = -INFINITY, hi_y = -INFINITY;
    for (uint32_t i = 0; i < r->instance_count; ++i) {
        for (uint32_t k = 0; k < e->bones_used; ++k) {
            const BsBone2x3 b = bones[headers[i].bone_offset + k];
            const float grow = (headers[i].flags & 1u)
                ? r->boil_amp * sqrtf(fmaxf(b.m00 * b.m00 + b.m10 * b.m10, b.m01 * b.m01 + b.m11 * b.m11)) : 0.0f;
            const float cx = 0.5f * (e->lo[0] + e->hi[0]), cy = 0.5f * (e->lo[1] + e->hi[1]);
            const float ex = 0.5f * (e->hi[0] - e->lo[0]), ey = 0.5f * (e->hi[1] - e->lo[1]);
            const float px = b.m00 * cx + b.m01 * cy + b.tx, py = b.m10 * cx + b.m11 * cy + b.ty;
            const float rx = fabsf(b.m00) * ex + fabsf(b.m01) * ey + grow;
            const float ry = fabsf(b.m10) * ex + fabsf(b.m11) * ey + grow;
            lo_x = fminf(lo_x, px - rx);
            lo_y = fminf(lo_y, py - ry);
            hi_x = fmaxf(hi_x, px + rx);
            hi_y = fmaxf(hi_y, py + ry);
        }
    }
    const uint32_t x0 = skin_clamp_px(floorf(lo_x * scale) - 1.0f, width);
    const uint32_t y0 = skin_clamp_px(floorf(lo_y * scale) - 1.0f, height);
    const uint32_t x1 = skin_clamp_px(ceilf(hi_x * scale) + 1.0f, width);
    const uint32_t y1 = skin_clamp_px(ceilf(hi_y * scale) + 1.0f, height);
    *out = (BsSkinDraw){
        .mesh = &e->mesh,
        .bones = bones,
        .headers = headers,
        .bone_bytes = (size_t)r->bone_count * sizeof(BsBone2x3),
        .header_bytes = (size_t)r->instance_count * sizeof(BsCharInstanceHeader),
        .uniforms = { (uint32_t)steps, stride, r->boil_amp, 0u },
        .instance_count = r->instance_count,
        .scissor = { x0, y0, x1 > x0 ? x1 - x0 : 0u, y1 > y0 ? y1 - y0 : 0u },
    };
    if (out->bone_bytes > BS_SH_INLINE_BYTES || out->header_bytes > BS_SH_INLINE_BYTES) {
        id<MTLDevice> device = bs_metal_device();
        out->bone_buf = [device newBufferWithBytes:bones length:out->bone_bytes options:MTLResourceStorageModeShared];
        if (out->header_bytes > BS_SH_INLINE_BYTES) {
            out->header_buf = [device newBufferWithBytes:headers length:out->header_bytes
                                                 options:MTLResourceStorageModeShared];
        }
        if (!out->bone_buf || (out->header_bytes > BS_SH_INLINE_BYTES && !out->header_buf)) {
            bs_err_set(err, cap, "allocating queued skin buffers");
            return false;
        }
    }
    return true;
}

#pragma GCC visibility pop

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_skins(const BsBone2x3 *bones, uint64_t nb,
                                                 const BsCharInstanceHeader *instances, uint64_t ni,
                                                 const BsSkinRun *runs, uint64_t nr) {
    pthread_mutex_lock(&bs_cv_mu);
    const bool ok = skin_store(&g_queued[bs_cv_selected], bones, nb, instances, ni, runs, nr);
    if (!ok) bs_cv_fail("invalid queued skin slice");
    pthread_mutex_unlock(&bs_cv_mu);
    return ok ? 1uLL : 0uLL;
}

BLOODSHOT_EXPORT uint64_t bloodshot_skin_mesh_upload(const BsSkinRestVertex *verts, uint64_t nv,
                                                     const uint32_t *opaque, uint64_t no,
                                                     const uint32_t *blend, uint64_t nb, uint32_t max_part_z) {
    pthread_mutex_lock(&bs_cv_mu);
    uint64_t handle = 0u;
    @autoreleasepool {
        handle = skin_upload_locked(verts, nv, opaque, no, blend, nb, max_part_z);
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return handle;
}

BLOODSHOT_EXPORT uint64_t bloodshot_skin_ring_write(uint64_t handle, const BsBone2x3 *bones, uint64_t nb,
                                                    const BsCharInstanceHeader *headers, uint64_t nc) {
    pthread_mutex_lock(&bs_cv_mu);
    uint64_t slot = 0u;
    @autoreleasepool {
        slot = skin_write_locked(handle, bones, nb, headers, nc);
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return slot;
}

BLOODSHOT_EXPORT uint64_t bloodshot_skin_encode(uint64_t handle, uint64_t slot, uint32_t char_count,
                                                float boil_amp, uint32_t w, uint32_t h,
                                                uint8_t *out, uint64_t len) {
    pthread_mutex_lock(&bs_cv_mu);
    bool ok = false;
    @autoreleasepool {
        ok = skin_draw_locked(handle, slot, char_count, boil_amp, w, h, out, len);
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok ? 1uLL : 0uLL;
}

BLOODSHOT_EXPORT void bloodshot_skin_mesh_release(uint64_t handle) {
    pthread_mutex_lock(&bs_cv_mu);
    if (handle != 0u && handle <= BS_SKIN_MESHES) g_skin[handle - 1u] = (BsSkinEntry){0};
    pthread_mutex_unlock(&bs_cv_mu);
}
