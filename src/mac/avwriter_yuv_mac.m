// GPU BT.709 limited-range YUV420P capture for Blood's FFmpeg pipe on macOS.
//
// Converts the finished BGRA8Unorm canvas frame directly on the frame's own Metal command buffer
// into a tightly packed planar YUV420P (I420) shared buffer (Y: 16..235, Cb/Cr: 16..240, MPEG-2 /
// H.264 left-sited 4:2:0 chroma, deterministic interleaved-gradient-noise dither keyed by
// (x, y, frame_ix)). No AVAssetWriter, Aqua session, XPC, or CPU swscale pass is used.
//
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "avwriter_internal.h"
#import "canvas_internal.h"
#import "media_shared.h"

#import <CommonCrypto/CommonDigest.h>

#include <math.h>
#include <stdatomic.h>
#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

// High slot numbers stay disjoint from AVAssetWriter (0..15) and RGB48 capture (128..143).
enum { YUV_BASE = 160, YUV_SLOTS = 16 };

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t frame_ix;
    uint32_t pad;
} YuvParams;

static BsYuvCapture yuv_slots[YUV_SLOTS];

bool bs_yuv420_is_handle(uint64_t handle) {
    const uint64_t low = handle & 0xFFuLL;
    return low > (uint64_t)YUV_BASE && low <= (uint64_t)(YUV_BASE + YUV_SLOTS);
}

BsYuvCapture *bs_yuv420_slot_locked(uint64_t handle) {
    uint32_t index = 0;
    uint64_t gen = 0;
    if (!bs_handle_split(handle, YUV_BASE + YUV_SLOTS, &index, &gen) || index < YUV_BASE) return NULL;
    BsYuvCapture *c = &yuv_slots[index - YUV_BASE];
    return c->ring[0].buf && gen == c->generation ? c : NULL;
}

static NSString *yuv_msl_source(void) {
    static NSString *source;
    if (source) return source;
    NSString *body = @
        "struct YuvParams {\n"
        "    uint width;\n"
        "    uint height;\n"
        "    uint frame_ix;\n"
        "    uint pad;\n"
        "};\n"
        "inline float3 av_bt709_ycc(float3 rgb) {\n"
        "    float y = dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));\n"
        "    return float3(y, (rgb.b - y) * (1.0f / 1.8556f), (rgb.r - y) * (1.0f / 1.5748f));\n"
        "}\n"
        "inline float av_yuv_noise(uint2 p, uint frame_ix, uint channel) {\n"
        "    float shift = 5.588238f * float((frame_ix + 1u + channel * 17u) & 63u);\n"
        "    return bs_ign(float2(float(p.x) + shift, float(p.y) + shift));\n"
        "}\n"
        "inline uchar av_yuv_code(float v, float noise, float lo, float hi) {\n"
        "    float near = round(v);\n"
        "    float q = abs(v - near) < 0.0625f ? near : floor(v + noise);\n"
        "    return uchar(clamp(q, lo, hi));\n"
        "}\n"
        "kernel void av_bgra_to_yuv420p(texture2d<float, access::read> src [[texture(0)]],\n"
        "                               device uchar *dst [[buffer(0)]],\n"
        "                               constant YuvParams &u [[buffer(1)]],\n"
        "                               uint2 block [[thread_position_in_grid]]) {\n"
        "    uint cw = u.width >> 1u;\n"
        "    uint ch = u.height >> 1u;\n"
        "    if (block.x >= cw || block.y >= ch) return;\n"
        "    uint2 o = block * 2u;\n"
        "    uint lx = o.x > 0u ? o.x - 1u : 0u;\n"
        "    device uchar2 *y_pairs = (device uchar2 *)dst;\n"
        "    float2 cc = float2(0.0f);\n"
        "    for (uint j = 0u; j < 2u; ++j) {\n"
        "        uint py = o.y + j;\n"
        "        cc += 0.125f * av_bt709_ycc(src.read(uint2(lx, py)).rgb).yz;\n"
        "        float3 v0 = av_bt709_ycc(src.read(uint2(o.x, py)).rgb);\n"
        "        float3 v1 = av_bt709_ycc(src.read(uint2(o.x + 1u, py)).rgb);\n"
        "        cc += 0.25f * v0.yz + 0.125f * v1.yz;\n"
        "        uchar y0 = av_yuv_code(16.0f + 219.0f * v0.x, av_yuv_noise(uint2(o.x, py), u.frame_ix, 0u), 16.0f, 235.0f);\n"
        "        uchar y1 = av_yuv_code(16.0f + 219.0f * v1.x, av_yuv_noise(uint2(o.x + 1u, py), u.frame_ix, 0u), 16.0f, 235.0f);\n"
        "        y_pairs[py * cw + block.x] = uchar2(y0, y1);\n"
        "    }\n"
        "    uint y_bytes = u.width * u.height;\n"
        "    uint uv_bytes = cw * ch;\n"
        "    uint cidx = block.y * cw + block.x;\n"
        "    dst[y_bytes + cidx] = av_yuv_code(128.0f + 224.0f * cc.x, av_yuv_noise(block, u.frame_ix, 1u), 16.0f, 240.0f);\n"
        "    dst[y_bytes + uv_bytes + cidx] = av_yuv_code(128.0f + 224.0f * cc.y, av_yuv_noise(block, u.frame_ix, 2u), 16.0f, 240.0f);\n"
        "}\n"
        "kernel void av_bgra_to_nv12(texture2d<float, access::read> src [[texture(0)]],\n"
        "                            texture2d<float, access::write> dst_y [[texture(1)]],\n"
        "                            texture2d<float, access::write> dst_uv [[texture(2)]],\n"
        "                            constant YuvParams &u [[buffer(0)]],\n"
        "                            uint2 block [[thread_position_in_grid]]) {\n"
        "    uint cw = u.width >> 1u;\n"
        "    uint ch = u.height >> 1u;\n"
        "    if (block.x >= cw || block.y >= ch) return;\n"
        "    uint2 o = block * 2u;\n"
        "    uint lx = o.x > 0u ? o.x - 1u : 0u;\n"
        "    float2 cc = float2(0.0f);\n"
        "    for (uint j = 0u; j < 2u; ++j) {\n"
        "        uint py = o.y + j;\n"
        "        cc += 0.125f * av_bt709_ycc(src.read(uint2(lx, py)).rgb).yz;\n"
        "        float3 v0 = av_bt709_ycc(src.read(uint2(o.x, py)).rgb);\n"
        "        float3 v1 = av_bt709_ycc(src.read(uint2(o.x + 1u, py)).rgb);\n"
        "        cc += 0.25f * v0.yz + 0.125f * v1.yz;\n"
        "        uchar y0 = av_yuv_code(16.0f + 219.0f * v0.x, av_yuv_noise(uint2(o.x, py), u.frame_ix, 0u), 16.0f, 235.0f);\n"
        "        uchar y1 = av_yuv_code(16.0f + 219.0f * v1.x, av_yuv_noise(uint2(o.x + 1u, py), u.frame_ix, 0u), 16.0f, 235.0f);\n"
        "        dst_y.write(float4(float(y0) * (1.0f / 255.0f), 0.0f, 0.0f, 1.0f), uint2(o.x, py));\n"
        "        dst_y.write(float4(float(y1) * (1.0f / 255.0f), 0.0f, 0.0f, 1.0f), uint2(o.x + 1u, py));\n"
        "    }\n"
        "    uchar cb = av_yuv_code(128.0f + 224.0f * cc.x, av_yuv_noise(block, u.frame_ix, 1u), 16.0f, 240.0f);\n"
        "    uchar cr = av_yuv_code(128.0f + 224.0f * cc.y, av_yuv_noise(block, u.frame_ix, 2u), 16.0f, 240.0f);\n"
        "    dst_uv.write(float4(float(cb) * (1.0f / 255.0f), float(cr) * (1.0f / 255.0f), 0.0f, 1.0f), block);\n"
        "}\n";
    source = [bs_metal_msl_common() stringByAppendingString:body];
    return source;
}

// Serialized by bs_cv_mu.
static id<MTLComputePipelineState> yuv_pipeline(char *err_buf, size_t err_cap) {
    static id<MTLComputePipelineState> pipeline;
    if (pipeline) return pipeline;
    pipeline = bs_metal_compile_pipeline(yuv_msl_source(), @"av_bgra_to_yuv420p", err_buf, err_cap);
    return pipeline;
}

static id<MTLComputePipelineState> nv12_pipeline(char *err_buf, size_t err_cap) {
    static id<MTLComputePipelineState> pipeline;
    if (pipeline) return pipeline;
    pipeline = bs_metal_compile_pipeline(yuv_msl_source(), @"av_bgra_to_nv12", err_buf, err_cap);
    return pipeline;
}

static BsYuvCapture *yuv_wait_slot_gpu_locked(uint64_t handle, BsYuvCapture *c) {
    if (!c || !c->has_staged) return c;
    dispatch_semaphore_t gd = c->ring[c->staged_idx].gpu_done;
    if (!gd) return c;
    c->ring[c->staged_idx].gpu_done = nil;
    pthread_mutex_unlock(&bs_cv_mu);
    dispatch_semaphore_wait(gd, DISPATCH_TIME_FOREVER);
    pthread_mutex_lock(&bs_cv_mu);
    return bs_yuv420_slot_locked(handle);
}

uint64_t bs_yuv420_open_internal(uint32_t w, uint32_t h, bool async_pipe, pid_t pid, int stdin_fd, int stderr_fd) {
    if (w < 2u || h < 2u || ((w | h) & 1u) != 0u || w > 16384u || h > 16384u) return 0;
    if (!bs_metal_device()) return 0;
    const uint64_t bytes = (uint64_t)w * (uint64_t)h * 3uLL / 2uLL;
    const uint32_t ring_n = async_pipe ? BS_YUV_RING_SLOTS : 1u;
    uint32_t max_if = bs_capture_max_in_flight();
    if (max_if < 1u) max_if = 1u;
    if (max_if > 3u) max_if = 3u;
    uint64_t handle = 0;
    pthread_mutex_lock(&bs_cv_mu);
    @autoreleasepool {
        char err[BS_ERR_CAP] = {0};
        if (!yuv_pipeline(err, sizeof(err))) {
            bs_av_set_error(err);
        } else {
            for (uint32_t i = 0; i < YUV_SLOTS; ++i) {
                BsYuvCapture *c = &yuv_slots[i];
                if (c->ring[0].buf) continue;
                bool ok = true;
                for (uint32_t s = 0; s < ring_n; ++s) {
                    if (!bs_shared_buf_ensure(&c->ring[s].buf, bytes)) { ok = false; break; }
                }
                if (ok) {
                    c->generation = bs_handle_next_gen(c->generation);
                    c->width = w;
                    c->height = h;
                    c->frame_ix = 0u;
                    c->stage_slot = 0u;
                    c->staged_idx = 0u;
                    c->last_slot = 0u;
                    c->committed_frames = 0u;
                    c->has_staged = false;
                    c->has_last = false;
                    c->async_pipe = async_pipe;
                    c->captured = false;
                    c->child_pid = pid;
                    c->stdin_fd = stdin_fd;
                    c->stderr_fd = stderr_fd;
                    atomic_init(&c->pipe_failed, false);
                    if (async_pipe) {
                        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
                            DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0);
                        c->pipe_queue = dispatch_queue_create("bloodshot.ffmpeg.pipe", attr);
                        c->pipe_group = dispatch_group_create();
                        c->in_flight_sem = dispatch_semaphore_create((long)max_if);
                    }
                    handle = bs_handle_make(YUV_BASE + i, c->generation);
                } else {
                    *c = (BsYuvCapture){ .generation = c->generation, .stdin_fd = -1, .stderr_fd = -1 };
                }
                break;
            }
        }
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return handle;
}

uint64_t bs_yuv420_open(uint32_t w, uint32_t h) {
    return bs_yuv420_open_internal(w, h, false, 0, -1, -1);
}

bool bs_yuv420_close(uint64_t handle, bool abort_pipe, bool *out_ok) {
    if (out_ok) *out_ok = true;
    if (!bs_yuv420_is_handle(handle)) return false;
    pthread_mutex_lock(&bs_cv_mu);
    BsYuvCapture *c = bs_yuv420_slot_locked(handle);
    if (!c) {
        pthread_mutex_unlock(&bs_cv_mu);
        return false;
    }
    const bool is_pipe = c->async_pipe;
    dispatch_group_t grp = c->pipe_group;
    pid_t pid = c->child_pid;
    int stdin_fd = c->stdin_fd;
    int stderr_fd = c->stderr_fd;
    if (abort_pipe) atomic_store(&c->pipe_failed, true);
    (void)yuv_wait_slot_gpu_locked(handle, c);
    pthread_mutex_unlock(&bs_cv_mu);

    bool ok = true;
    if (is_pipe) ok = bs_yuv420_pipe_finish(c, abort_pipe, grp, pid, stdin_fd, stderr_fd);

    pthread_mutex_lock(&bs_cv_mu);
    c = bs_yuv420_slot_locked(handle);
    if (c) *c = (BsYuvCapture){ .generation = c->generation, .stdin_fd = -1, .stderr_fd = -1 };
    pthread_mutex_unlock(&bs_cv_mu);
    if (out_ok) *out_ok = ok;
    return true;
}

// Called under bs_cv_mu from bs_av_stage_target.
bool bs_yuv420_stage(uint64_t handle, BsAvTarget *target) {
    BsYuvCapture *c = bs_yuv420_slot_locked(handle);
    if (!c) return false;
    if (c->async_pipe) {
        if (c->has_staged) {
            c = yuv_wait_slot_gpu_locked(handle, c);
            if (!c) return false;
            c->has_staged = false;
            if (c->in_flight_sem) dispatch_semaphore_signal(c->in_flight_sem);
        }
        if (atomic_load(&c->pipe_failed)) return false;
        dispatch_semaphore_t sem = c->in_flight_sem;
        if (sem) {
            pthread_mutex_unlock(&bs_cv_mu);
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            pthread_mutex_lock(&bs_cv_mu);
        }
        c = bs_yuv420_slot_locked(handle);
        if (!c || atomic_load(&c->pipe_failed)) {
            if (sem) dispatch_semaphore_signal(sem);
            return false;
        }
        const uint32_t idx = c->stage_slot;
        c->stage_slot = (idx + 1u) % BS_YUV_RING_SLOTS;
        c->staged_idx = idx;
        c->has_staged = true;
        c->ring[idx].gpu_done = nil;
        c->ring[idx].gpu_failed = false;
        c->ring[idx].captured = false;
        c->captured = false;
        target->yuv_buf = c->ring[idx].buf;
        target->yuv_w = c->width;
        target->yuv_h = c->height;
        target->yuv_frame = c->frame_ix;
        return true;
    }
    c->staged_idx = 0u;
    c->has_staged = true;
    c->ring[0].gpu_done = nil;
    c->ring[0].gpu_failed = false;
    c->ring[0].captured = false;
    c->captured = false;
    target->yuv_buf = c->ring[0].buf;
    target->yuv_w = c->width;
    target->yuv_h = c->height;
    target->yuv_frame = c->frame_ix;
    return true;
}

bool bs_yuv420_attach_cb(uint64_t handle, id<MTLCommandBuffer> cb) {
    BsYuvCapture *c = bs_yuv420_slot_locked(handle);
    if (!c || !c->has_staged || !cb) return false;
    BsYuvRingSlot *slot = &c->ring[c->staged_idx];
    dispatch_semaphore_t done_sem = dispatch_semaphore_create(0);
    slot->gpu_done = done_sem;
    slot->gpu_failed = false;
    bool *failed_ptr = &slot->gpu_failed;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status != MTLCommandBufferStatusCompleted || done.error != nil) {
            *failed_ptr = true;
            bs_av_set_error_ns(@"Metal YUV420P command buffer failed", done.error);
        }
        dispatch_semaphore_signal(done_sem);
    }];
    return true;
}

// Called under bs_cv_mu from bs_av_mark_captured.
bool bs_yuv420_mark(uint64_t handle, bool ok) {
    BsYuvCapture *c = bs_yuv420_slot_locked(handle);
    if (!c) return false;
    if (ok && c->has_staged) {
        c->ring[c->staged_idx].captured = true;
        c->captured = true;
        c->frame_ix += 1u;
    } else {
        c->captured = false;
        if (c->async_pipe && c->has_staged) {
            c = yuv_wait_slot_gpu_locked(handle, c);
            if (c) {
                c->has_staged = false;
                if (c->in_flight_sem) dispatch_semaphore_signal(c->in_flight_sem);
            }
        }
    }
    return true;
}

bool bs_av_encode_yuv420p(id<MTLCommandBuffer> cb, id<MTLTexture> src_unorm, id<MTLBuffer> dst_yuv,
                          uint32_t w, uint32_t h, uint32_t frame_ix, bool need_buf_barrier,
                          char *err_buf, size_t err_cap) {
    if (w < 2u || h < 2u || ((w | h) & 1u) != 0u || !src_unorm || !dst_yuv) {
        bs_err_set(err_buf, err_cap, "invalid dimensions or buffers for GPU YUV420P encode");
        return false;
    }
    id<MTLComputePipelineState> pipe = yuv_pipeline(err_buf, err_cap);
    if (!pipe) return false;
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "BT.709 YUV420P", err_buf, err_cap);
    if (!ce) return false;
    if (need_buf_barrier) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    const YuvParams params = { w, h, frame_ix, 0u };
    [ce setComputePipelineState:pipe];
    [ce setTexture:src_unorm atIndex:0];
    [ce setBuffer:dst_yuv offset:0 atIndex:0];
    [ce setBytes:&params length:sizeof(params) atIndex:1];
    return bs_metal_dispatch(ce, w / 2u, h / 2u);
}

bool bs_av_encode_nv12(id<MTLCommandBuffer> cb, id<MTLTexture> src_unorm, id<MTLTexture> dst_y,
                       id<MTLTexture> dst_uv, uint32_t w, uint32_t h, uint32_t frame_ix,
                       bool need_buf_barrier, char *err_buf, size_t err_cap) {
    if (w < 2u || h < 2u || ((w | h) & 1u) != 0u || !src_unorm || !dst_y || !dst_uv) {
        bs_err_set(err_buf, err_cap, "invalid dimensions or textures for GPU NV12 encode");
        return false;
    }
    id<MTLComputePipelineState> pipe = nv12_pipeline(err_buf, err_cap);
    if (!pipe) return false;
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "BT.709 NV12", err_buf, err_cap);
    if (!ce) return false;
    if (need_buf_barrier) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    const YuvParams params = { w, h, frame_ix, 0u };
    [ce setComputePipelineState:pipe];
    [ce setTexture:src_unorm atIndex:0];
    [ce setTexture:dst_y atIndex:1];
    [ce setTexture:dst_uv atIndex:2];
    [ce setBytes:&params length:sizeof(params) atIndex:0];
    return bs_metal_dispatch(ce, w / 2u, h / 2u);
}

static inline float yuv_fract(float x) { return x - floorf(x); }

static inline float yuv_noise_cpu(uint32_t x, uint32_t y, uint32_t frame_ix, uint32_t channel) {
    const float shift = 5.588238f * (float)((frame_ix + 1u + channel * 17u) & 63u);
    return yuv_fract(52.9829189f * yuv_fract(0.06711056f * ((float)x + shift) + 0.00583715f * ((float)y + shift)));
}

static inline uint8_t yuv_code_cpu(float v, float noise, float lo, float hi) {
    const float near = roundf(v);
    float q = fabsf(v - near) < 0.0625f ? near : floorf(v + noise);
    if (q < lo) q = lo;
    if (q > hi) q = hi;
    return (uint8_t)q;
}

static inline void bt709_ycc_cpu(const uint8_t *bgra, float *out_y, float *out_cb, float *out_cr) {
    const float b = (float)bgra[0] * (1.0f / 255.0f);
    const float g = (float)bgra[1] * (1.0f / 255.0f);
    const float r = (float)bgra[2] * (1.0f / 255.0f);
    const float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    *out_y = y;
    *out_cb = (b - y) * (1.0f / 1.8556f);
    *out_cr = (r - y) * (1.0f / 1.5748f);
}

// Mirrors av_bgra_to_yuv420p for direct CPU-buffer Encoder.write_frame callers.
void bs_yuv420_bgra_to_yuv420p_cpu(const uint8_t *bgra, uint8_t *dst, uint32_t w, uint32_t h, uint32_t frame_ix) {
    const uint32_t cw = w >> 1u;
    const uint32_t ch = h >> 1u;
    const size_t y_bytes = (size_t)w * (size_t)h;
    const size_t uv_bytes = (size_t)cw * (size_t)ch;
    uint8_t *u_plane = dst + y_bytes;
    uint8_t *v_plane = u_plane + uv_bytes;
    for (uint32_t by = 0; by < ch; ++by) {
        for (uint32_t bx = 0; bx < cw; ++bx) {
            const uint32_t ox = bx * 2u;
            const uint32_t lx = ox > 0u ? ox - 1u : 0u;
            float cb = 0.0f, cr = 0.0f;
            for (uint32_t j = 0; j < 2u; ++j) {
                const uint32_t py = by * 2u + j;
                const uint8_t *row = bgra + (size_t)py * (size_t)w * 4u;
                float yl, cbl, crl, y0, cb0, cr0, y1, cb1, cr1;
                bt709_ycc_cpu(row + (size_t)lx * 4u, &yl, &cbl, &crl);
                bt709_ycc_cpu(row + (size_t)ox * 4u, &y0, &cb0, &cr0);
                bt709_ycc_cpu(row + (size_t)(ox + 1u) * 4u, &y1, &cb1, &cr1);
                cb += 0.125f * cbl + 0.25f * cb0 + 0.125f * cb1;
                cr += 0.125f * crl + 0.25f * cr0 + 0.125f * cr1;
                dst[(size_t)py * w + ox] = yuv_code_cpu(16.0f + 219.0f * y0, yuv_noise_cpu(ox, py, frame_ix, 0u), 16.0f, 235.0f);
                dst[(size_t)py * w + ox + 1u] = yuv_code_cpu(16.0f + 219.0f * y1, yuv_noise_cpu(ox + 1u, py, frame_ix, 0u), 16.0f, 235.0f);
            }
            const size_t cidx = (size_t)by * cw + bx;
            u_plane[cidx] = yuv_code_cpu(128.0f + 224.0f * cb, yuv_noise_cpu(bx, by, frame_ix, 1u), 16.0f, 240.0f);
            v_plane[cidx] = yuv_code_cpu(128.0f + 224.0f * cr, yuv_noise_cpu(bx, by, frame_ix, 2u), 16.0f, 240.0f);
        }
    }
}

bool bs_yuv420_receipt(uint64_t handle, uint8_t *digest) {
    pthread_mutex_lock(&bs_cv_mu);
    BsYuvCapture *c = bs_yuv420_slot_locked(handle);
    bool ok = false;
    if (c && c->captured) {
        c = yuv_wait_slot_gpu_locked(handle, c);
        if (c && c->captured) {
            const size_t bytes = (size_t)c->width * (size_t)c->height * 3u / 2u;
            ok = bytes <= UINT32_MAX && CC_SHA256(c->ring[c->staged_idx].buf.contents, (CC_LONG)bytes, digest) != NULL;
        }
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok;
}

BLOODSHOT_EXPORT uint64_t bloodshot_av_read_captured(uint64_t handle, const uint8_t *bgra, uint64_t bgra_len,
                                                     uint8_t *out, uint64_t out_cap) {
    if (!out || !bs_yuv420_is_handle(handle)) {
        bs_av_set_error("invalid YUV420P capture handle in read_captured");
        return 0uLL;
    }
    pthread_mutex_lock(&bs_cv_mu);
    BsYuvCapture *c = bs_yuv420_slot_locked(handle);
    if (!c) {
        pthread_mutex_unlock(&bs_cv_mu);
        bs_av_set_error("closed or invalid YUV420P capture handle");
        return 0uLL;
    }
    const uint32_t w = c->width, h = c->height;
    const size_t need = (size_t)w * (size_t)h * 3u / 2u;
    const size_t bgra_need = (size_t)w * (size_t)h * 4u;
    if (out_cap < need) {
        pthread_mutex_unlock(&bs_cv_mu);
        bs_av_set_error("YUV420P output buffer too small");
        return 0uLL;
    }
    if (bgra && bgra_len >= bgra_need) {
        const uint32_t fix = c->frame_ix++;
        pthread_mutex_unlock(&bs_cv_mu);
        bs_yuv420_bgra_to_yuv420p_cpu(bgra, out, w, h, fix);
        return 1uLL;
    }
    if (!c->captured) {
        pthread_mutex_unlock(&bs_cv_mu);
        bs_av_set_error("the GPU canvas did not capture a YUV420P frame");
        return 0uLL;
    }
    c = yuv_wait_slot_gpu_locked(handle, c);
    if (!c || !c->captured) {
        pthread_mutex_unlock(&bs_cv_mu);
        bs_av_set_error("closed YUV420P capture handle during read_captured");
        return 0uLL;
    }
    memcpy(out, c->ring[c->staged_idx].buf.contents, need);
    pthread_mutex_unlock(&bs_cv_mu);
    return 1uLL;
}

#pragma GCC visibility pop
