// Native shutter draws and oversized project layers rasterize before effects,
// matte routing and LayerComp.
#import "canvas_internal.h"
#import "../vendor/ui/mac/ui_types.h"
#import "../vendor/ui/mac/shaders_msl.h"
#include <stdlib.h>

#pragma GCC visibility push(hidden)

enum { BS_UI_TRIS = 4096, BS_PROJECT_TRIS = 1048576, BS_MSAA_SAMPLES = 4 };

static const MTLPixelFormat BS_MESH_DEPTH = MTLPixelFormatDepth32Float_Stencil8;

typedef struct {
    id<MTLDevice> device;
    id<MTLLibrary> lib;
    id<MTLRenderPipelineState> quad_1x;
    id<MTLRenderPipelineState> quad_4x;
    id<MTLRenderPipelineState> tri_opaque;
    id<MTLRenderPipelineState> tri_opaque_idx;
    id<MTLRenderPipelineState> tri_blend;
    id<MTLRenderPipelineState> tri_blend_idx;
    id<MTLRenderPipelineState> skin_opaque;
    id<MTLRenderPipelineState> skin_blend;
    id<MTLRenderPipelineState> stroke_quad_4x;
    id<MTLRenderPipelineState> blit_over;
    id<MTLDepthStencilState> depth_opaque;
    id<MTLDepthStencilState> depth_blend;
    id<MTLDepthStencilState> depth_none;
    id<MTLDepthStencilState> write_opaque;
    id<MTLDepthStencilState> write_blend;
    id<MTLDepthStencilState> test_opaque;
    id<MTLDepthStencilState> test_blend;
    id<MTLDepthStencilState> stencil_reset;
    id<MTLDepthStencilState> depth_reset;
    id<MTLRenderPipelineState> stencil_clear;
    id<MTLTexture> msaa_color;
    id<MTLTexture> msaa_depth;
    id<MTLTexture> mesh_resolve;
    uint32_t msaa_w;
    uint32_t msaa_h;
    MTLPixelFormat msaa_fmt;
    uint32_t *idx_scratch;
    size_t idx_cap;
} BsMeshRasterState;

// Serialized by the canvas lock on the shared Metal device.
static BsMeshRasterState g_mr;

bool bs_tris_queued(const TriInst *tris, uint64_t count) {
    for (uint64_t i = 0; i < count; ++i) {
        if (tris[i].meta[1] & BS_TRI_QUEUED_RUN) return true;
    }
    return false;
}

bool bs_tris_stencilled(const TriInst *tris, uint64_t count) {
    for (uint64_t i = 0; i < count; ++i) {
        if (tris[i].meta[1] & BS_TRI_STENCIL_MASK) return true;
    }
    return false;
}

static bool tri_is_opaque(const TriInst *t) {
    return t->ink_a[3] >= (_Float16)0.999f &&
           t->ink_b[3] >= (_Float16)0.999f &&
           t->ink_c[3] >= (_Float16)0.999f &&
           t->meta[0] == UINT32_MAX;
}

static id<MTLRenderPipelineState> make_pso(id<MTLDevice> device, id<MTLLibrary> lib,
                                           NSString *vs_name, NSString *fs_name,
                                           MTLPixelFormat color_fmt, NSUInteger samples,
                                           MTLPixelFormat depth_fmt, bool blend, bool dual_src,
                                           char *err, size_t cap) {
    MTLRenderPipelineDescriptor *desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [lib newFunctionWithName:vs_name];
    desc.fragmentFunction = [lib newFunctionWithName:fs_name];
    if (!desc.vertexFunction || !desc.fragmentFunction) {
        bs_err_set(err, cap, "missing UI raster shader entry points");
        return nil;
    }
    desc.rasterSampleCount = samples;
    desc.depthAttachmentPixelFormat = depth_fmt;
    desc.stencilAttachmentPixelFormat = depth_fmt == BS_MESH_DEPTH ? depth_fmt : MTLPixelFormatInvalid;
    MTLRenderPipelineColorAttachmentDescriptor *a = desc.colorAttachments[0];
    a.pixelFormat = color_fmt;
    a.blendingEnabled = blend;
    if (blend) {
        a.rgbBlendOperation = a.alphaBlendOperation = MTLBlendOperationAdd;
        a.sourceRGBBlendFactor = a.sourceAlphaBlendFactor = MTLBlendFactorOne;
        // quad_fs returns a separate coverage mask in its second output.
        a.destinationRGBBlendFactor = a.destinationAlphaBlendFactor =
            dual_src ? MTLBlendFactorOneMinusSource1Alpha : MTLBlendFactorOneMinusSourceAlpha;
    }
    NSError *error = nil;
    id<MTLRenderPipelineState> pso = [device newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!pso) bs_err_set_ns(err, cap, "failed creating UI raster pipeline", error);
    return pso;
}

static id<MTLDepthStencilState> make_depth(id<MTLDevice> device, MTLCompareFunction depth, bool depth_write,
                                           MTLCompareFunction stencil, MTLStencilOperation pass_op) {
    MTLStencilDescriptor *st = [MTLStencilDescriptor new];
    st.stencilCompareFunction = stencil;
    st.depthStencilPassOperation = pass_op;
    st.readMask = 1u;
    st.writeMask = 1u;
    MTLDepthStencilDescriptor *ds = [MTLDepthStencilDescriptor new];
    ds.depthCompareFunction = depth;
    ds.depthWriteEnabled = depth_write;
    ds.frontFaceStencil = st;
    ds.backFaceStencil = st;
    return [device newDepthStencilStateWithDescriptor:ds];
}

static id<MTLRenderPipelineState> make_stencil_clear(id<MTLDevice> device, id<MTLLibrary> lib,
                                                     MTLPixelFormat color_fmt, char *err, size_t cap) {
    MTLRenderPipelineDescriptor *desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [lib newFunctionWithName:@"tri_hw_blit_vs"];
    desc.rasterSampleCount = BS_MSAA_SAMPLES;
    desc.depthAttachmentPixelFormat = BS_MESH_DEPTH;
    desc.stencilAttachmentPixelFormat = BS_MESH_DEPTH;
    desc.colorAttachments[0].pixelFormat = color_fmt;
    desc.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
    NSError *error = nil;
    id<MTLRenderPipelineState> pso = [device newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!pso) bs_err_set_ns(err, cap, "failed creating stencil clear pipeline", error);
    return pso;
}

static bool ensure_pipelines(id<MTLDevice> device, MTLPixelFormat fmt, char *err, size_t cap) {
    if (g_mr.device == device && g_mr.tri_opaque && g_mr.msaa_fmt == fmt) return true;
    if (g_mr.device != device || !g_mr.lib) {
        MTLCompileOptions *opts = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSError *error = nil;
        NSString *source = [NSString stringWithUTF8String:ui_shaders_msl];
        g_mr.lib = [device newLibraryWithSource:source options:opts error:&error];
        if (!g_mr.lib) {
            bs_err_set_ns(err, cap, "failed compiling UI raster shaders", error);
            return false;
        }
        MTLDepthStencilDescriptor *ds = [MTLDepthStencilDescriptor new];
        ds.depthCompareFunction = MTLCompareFunctionLess;
        ds.depthWriteEnabled = YES;
        g_mr.depth_opaque = [device newDepthStencilStateWithDescriptor:ds];
        ds.depthWriteEnabled = NO;
        g_mr.depth_blend = [device newDepthStencilStateWithDescriptor:ds];
        ds.depthCompareFunction = MTLCompareFunctionAlways;
        g_mr.depth_none = [device newDepthStencilStateWithDescriptor:ds];
        g_mr.write_opaque = make_depth(device, MTLCompareFunctionLess, true, MTLCompareFunctionAlways, MTLStencilOperationReplace);
        g_mr.write_blend = make_depth(device, MTLCompareFunctionLess, false, MTLCompareFunctionAlways, MTLStencilOperationReplace);
        g_mr.test_opaque = make_depth(device, MTLCompareFunctionLess, true, MTLCompareFunctionEqual, MTLStencilOperationKeep);
        g_mr.test_blend = make_depth(device, MTLCompareFunctionLess, false, MTLCompareFunctionEqual, MTLStencilOperationKeep);
        g_mr.stencil_reset = make_depth(device, MTLCompareFunctionAlways, false, MTLCompareFunctionAlways, MTLStencilOperationReplace);
        ds.depthWriteEnabled = YES;
        g_mr.depth_reset = [device newDepthStencilStateWithDescriptor:ds];
        if (!g_mr.depth_reset || !g_mr.write_opaque || !g_mr.write_blend || !g_mr.test_opaque || !g_mr.test_blend || !g_mr.stencil_reset) {
            bs_err_set(err, cap, "failed creating stencil states");
            return false;
        }
        if (!g_mr.depth_opaque || !g_mr.depth_blend || !g_mr.depth_none) {
            bs_err_set(err, cap, "failed creating depth stencil states");
            return false;
        }
        g_mr.device = device;
    }
    g_mr.quad_1x = make_pso(device, g_mr.lib, @"quad_vs", @"quad_fs", fmt, 1, MTLPixelFormatInvalid, true, true, err, cap);
    g_mr.quad_4x = g_mr.quad_1x ? make_pso(device, g_mr.lib, @"quad_vs", @"quad_fs", fmt, BS_MSAA_SAMPLES, BS_MESH_DEPTH, true, true, err, cap) : nil;
    g_mr.tri_opaque = g_mr.quad_4x ? make_pso(device, g_mr.lib, @"tri_hw_vs", @"tri_hw_opaque_fs", fmt, BS_MSAA_SAMPLES, BS_MESH_DEPTH, false, false, err, cap) : nil;
    g_mr.tri_opaque_idx = g_mr.tri_opaque ? make_pso(device, g_mr.lib, @"tri_hw_indexed_vs", @"tri_hw_opaque_fs", fmt, BS_MSAA_SAMPLES, BS_MESH_DEPTH, false, false, err, cap) : nil;
    g_mr.tri_blend = g_mr.tri_opaque_idx ? make_pso(device, g_mr.lib, @"tri_hw_blend_vs", @"tri_hw_blend_fs", fmt, BS_MSAA_SAMPLES, BS_MESH_DEPTH, true, false, err, cap) : nil;
    g_mr.tri_blend_idx = g_mr.tri_blend ? make_pso(device, g_mr.lib, @"tri_hw_blend_indexed_vs", @"tri_hw_blend_fs", fmt, BS_MSAA_SAMPLES, BS_MESH_DEPTH, true, false, err, cap) : nil;
    g_mr.skin_opaque = g_mr.tri_blend_idx ? make_pso(device, g_mr.lib, @"skin_hw_opaque_vs", @"tri_hw_opaque_fs", fmt, BS_MSAA_SAMPLES, BS_MESH_DEPTH, false, false, err, cap) : nil;
    g_mr.skin_blend = g_mr.skin_opaque ? make_pso(device, g_mr.lib, @"skin_hw_blend_vs", @"tri_hw_blend_fs", fmt, BS_MSAA_SAMPLES, BS_MESH_DEPTH, true, false, err, cap) : nil;
    g_mr.stroke_quad_4x = g_mr.skin_blend ? make_pso(device, g_mr.lib, @"stroke_quad_vs", @"stroke_quad_fs", fmt, BS_MSAA_SAMPLES, BS_MESH_DEPTH, true, false, err, cap) : nil;
    g_mr.blit_over = g_mr.stroke_quad_4x ? make_pso(device, g_mr.lib, @"tri_hw_blit_vs", @"tri_hw_blit_fs", fmt, 1, MTLPixelFormatInvalid, true, false, err, cap) : nil;
    g_mr.stencil_clear = g_mr.blit_over ? make_stencil_clear(device, g_mr.lib, fmt, err, cap) : nil;
    if (!g_mr.stencil_clear) return false;
    g_mr.msaa_fmt = fmt;
    return true;
}

static bool ensure_msaa_targets(id<MTLDevice> device, uint32_t w, uint32_t h, MTLPixelFormat fmt,
                                bool need_resolve, char *err, size_t cap) {
    if (g_mr.msaa_color && g_mr.msaa_depth && g_mr.msaa_w == w && g_mr.msaa_h == h &&
        g_mr.msaa_color.pixelFormat == fmt && g_mr.msaa_color.device == device &&
        (!need_resolve || (g_mr.mesh_resolve && g_mr.mesh_resolve.width == w &&
                           g_mr.mesh_resolve.height == h && g_mr.mesh_resolve.pixelFormat == fmt))) {
        return true;
    }
    if (!g_mr.msaa_color || !g_mr.msaa_depth || g_mr.msaa_w != w || g_mr.msaa_h != h ||
        g_mr.msaa_color.pixelFormat != fmt || g_mr.msaa_color.device != device) {
        g_mr.msaa_color = nil;
        g_mr.msaa_depth = nil;
        g_mr.mesh_resolve = nil;
        MTLTextureDescriptor *cd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
        cd.textureType = MTLTextureType2DMultisample;
        cd.sampleCount = BS_MSAA_SAMPLES;
        cd.storageMode = MTLStorageModeMemoryless;
        cd.usage = MTLTextureUsageRenderTarget;
        g_mr.msaa_color = [device newTextureWithDescriptor:cd];

        MTLTextureDescriptor *dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:BS_MESH_DEPTH width:w height:h mipmapped:NO];
        dd.textureType = MTLTextureType2DMultisample;
        dd.sampleCount = BS_MSAA_SAMPLES;
        dd.storageMode = MTLStorageModeMemoryless;
        dd.usage = MTLTextureUsageRenderTarget;
        g_mr.msaa_depth = [device newTextureWithDescriptor:dd];
        if (!g_mr.msaa_color || !g_mr.msaa_depth) {
            bs_err_set(err, cap, "failed allocating memoryless 4x MSAA attachments");
            return false;
        }
        g_mr.msaa_w = w;
        g_mr.msaa_h = h;
    }
    if (need_resolve && !g_mr.mesh_resolve) {
        MTLTextureDescriptor *rd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
        rd.storageMode = MTLStorageModePrivate;
        rd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        g_mr.mesh_resolve = [device newTextureWithDescriptor:rd];
        if (!g_mr.mesh_resolve) {
            bs_err_set(err, cap, "failed allocating MSAA mesh resolve target");
            return false;
        }
    }
    return true;
}

static void bind_triangles(id<MTLRenderCommandEncoder> enc, id<MTLBuffer> upload, const TriInst *data, uint64_t count) {
    const ClipRect unused_clip = {0};
    if (upload) {
        [enc setVertexBuffer:upload offset:0 atIndex:0];
    } else {
        [enc setVertexBytes:data length:count * sizeof(*data) atIndex:0];
    }
    [enc setFragmentBytes:&unused_clip length:sizeof(unused_clip) atIndex:2];
}

static void draw_skin(id<MTLRenderCommandEncoder> enc, const BsSkinDraw *d, const FrameUniforms *u) {
    const BsSkinMesh *mesh = d->mesh;
    const ClipRect unused_clip = {0};
    [enc setVertexBuffer:mesh->vertex_buf offset:0 atIndex:0];
    if (d->bone_buf) {
        [enc setVertexBuffer:d->bone_buf offset:0 atIndex:2];
    } else {
        [enc setVertexBytes:d->bones length:d->bone_bytes atIndex:2];
    }
    if (d->header_buf) {
        [enc setVertexBuffer:d->header_buf offset:0 atIndex:3];
    } else {
        [enc setVertexBytes:d->headers length:d->header_bytes atIndex:3];
    }
    [enc setVertexBytes:&d->uniforms length:sizeof(d->uniforms) atIndex:4];
    if (mesh->opaque_index_count > 0u) {
        [enc setRenderPipelineState:g_mr.skin_opaque];
        [enc setDepthStencilState:g_mr.depth_opaque];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:mesh->opaque_index_count
                         indexType:MTLIndexTypeUInt32 indexBuffer:mesh->index_buf indexBufferOffset:0
                     instanceCount:d->instance_count];
    }
    if (mesh->blend_index_count > 0u) {
        [enc setRenderPipelineState:g_mr.skin_blend];
        [enc setDepthStencilState:g_mr.depth_blend];
        [enc setFragmentBytes:u length:sizeof(*u) atIndex:1];
        [enc setFragmentBytes:&unused_clip length:sizeof(unused_clip) atIndex:2];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:mesh->blend_index_count
                         indexType:MTLIndexTypeUInt32 indexBuffer:mesh->index_buf
                 indexBufferOffset:(NSUInteger)mesh->opaque_index_count * sizeof(uint32_t)
                     instanceCount:d->instance_count];
    }
}

static void reset_depth(id<MTLRenderCommandEncoder> enc, uint32_t width, uint32_t height) {
    [enc setViewport:(MTLViewport){0, 0, width, height, 1.0, 1.0}];
    [enc setRenderPipelineState:g_mr.stencil_clear];
    [enc setDepthStencilState:g_mr.depth_reset];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc setViewport:(MTLViewport){0, 0, width, height, 0.0, 1.0}];
}

static bool encode_skin_run(id<MTLRenderCommandEncoder> enc, const TriInst *marker, const FrameUniforms *u,
                            char *err, size_t cap) {
    const uint32_t width = g_mr.msaa_w, height = g_mr.msaa_h;
    BsSkinDraw d;
    if (!bs_skin_prepare(marker->meta[2], marker, u->scale, width, height, &d, err, cap)) return false;
    if (!d.scissor.width || !d.scissor.height) return true;
    [enc setScissorRect:d.scissor];
    reset_depth(enc, width, height);
    draw_skin(enc, &d, u);
    reset_depth(enc, width, height);
    [enc setScissorRect:(MTLScissorRect){0, 0, width, height}];
    return true;
}

static bool encode_ordered_runs(id<MTLRenderCommandEncoder> enc, id<MTLDevice> device, id<MTLBuffer> upload,
                                const TriInst *data, uint64_t count, const FrameUniforms *u, char *err, size_t cap) {
    bind_triangles(enc, upload, data, count);
    bool dirty = false;
    uint32_t previous = 0u;
    for (uint64_t first = 0; first < count;) {
        if (data[first].meta[1] & BS_TRI_SKIN_RUN) {
            const uint32_t total = (uint32_t)count;
            if (!encode_skin_run(enc, &data[first], u, err, cap)) return false;
            bind_triangles(enc, upload, data, count);
            [enc setVertexBytes:&total length:sizeof(total) atIndex:3];
            ++first;
            continue;
        }
        if (data[first].meta[1] & BS_TRI_STROKE_RUN) {
            const uint32_t run = data[first].meta[2];
            const float z = (float)(count - first) / (float)(count + 1u);
            [enc setRenderPipelineState:g_mr.stroke_quad_4x];
            [enc setDepthStencilState:g_mr.depth_blend];
            if (!bs_stroke_draw(enc, device, run, &data[first], z, err, cap)) return false;
            bind_triangles(enc, upload, data, count);
            ++first;
            continue;
        }
        const uint32_t mode = data[first].meta[1] & BS_TRI_STENCIL_MASK;
        if (mode == BS_TRI_STENCIL_MASK) {
            bs_err_set(err, cap, "a triangle cannot both write and test the stencil mask");
            return false;
        }
        const bool opaque = tri_is_opaque(&data[first]);
        uint64_t end = first + 1u;
        while (end < count && !(data[end].meta[1] & BS_TRI_QUEUED_RUN) && (data[end].meta[1] & BS_TRI_STENCIL_MASK) == mode &&
               tri_is_opaque(&data[end]) == opaque) ++end;
        if (mode == BS_TRI_STENCIL_WRITE) {
            if (dirty && previous != BS_TRI_STENCIL_WRITE) {
                [enc setRenderPipelineState:g_mr.stencil_clear];
                [enc setDepthStencilState:g_mr.stencil_reset];
                [enc setStencilReferenceValue:0u];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
            dirty = true;
        }
        previous = mode;
        id<MTLDepthStencilState> state = opaque ? g_mr.depth_opaque : g_mr.depth_blend;
        if (mode == BS_TRI_STENCIL_WRITE) state = opaque ? g_mr.write_opaque : g_mr.write_blend;
        if (mode == BS_TRI_STENCIL_TEST) state = opaque ? g_mr.test_opaque : g_mr.test_blend;
        [enc setRenderPipelineState:opaque ? g_mr.tri_opaque : g_mr.tri_blend];
        [enc setDepthStencilState:state];
        [enc setStencilReferenceValue:1u];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:(NSUInteger)first * 3u vertexCount:(NSUInteger)(end - first) * 3u];
        first = end;
    }
    return true;
}

static void bind_target_px(id<MTLRenderCommandEncoder> enc, id<MTLTexture> target) {
    const float target_px[2] = { (float)target.width, (float)target.height };
    [enc setFragmentBytes:target_px length:sizeof(target_px) atIndex:4];
}

static id<MTLRenderCommandEncoder> mesh_pass(id<MTLCommandBuffer> cb, id<MTLTexture> resolve) {
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = g_mr.msaa_color;
    pass.colorAttachments[0].resolveTexture = resolve;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
    pass.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    pass.depthAttachment.texture = g_mr.msaa_depth;
    pass.depthAttachment.loadAction = MTLLoadActionClear;
    pass.depthAttachment.clearDepth = 1.0;
    pass.depthAttachment.storeAction = MTLStoreActionDontCare;
    pass.stencilAttachment.texture = g_mr.msaa_depth;
    pass.stencilAttachment.loadAction = MTLLoadActionClear;
    pass.stencilAttachment.clearStencil = 0u;
    pass.stencilAttachment.storeAction = MTLStoreActionDontCare;
    return [cb renderCommandEncoderWithDescriptor:pass];
}

static bool partition_triangles(const TriInst *tris, uint64_t count,
                                uint64_t *out_opaque, uint64_t *out_blend,
                                char *err, size_t cap) {
    uint64_t n_op = 0;
    for (uint64_t i = 0; i < count; ++i) {
        if (tri_is_opaque(&tris[i])) ++n_op;
    }
    *out_opaque = n_op;
    *out_blend = count - n_op;
    if (n_op == 0 || n_op == count) return true;
    if (count > g_mr.idx_cap) {
        uint32_t *next = realloc(g_mr.idx_scratch, (size_t)count * sizeof(uint32_t));
        if (!next) {
            bs_err_set(err, cap, "failed allocating triangle partition scratch");
            return false;
        }
        g_mr.idx_scratch = next;
        g_mr.idx_cap = (size_t)count;
    }
    uint64_t op_i = 0;
    uint64_t bl_i = n_op;
    for (uint64_t i = 0; i < count; ++i) {
        if (tri_is_opaque(&tris[i])) {
            g_mr.idx_scratch[op_i++] = (uint32_t)i;
        } else {
            g_mr.idx_scratch[bl_i++] = (uint32_t)i;
        }
    }
    return true;
}

static bool encode_triangles_hw(id<MTLRenderCommandEncoder> enc, id<MTLDevice> device,
                                id<MTLBuffer> upload, const TriInst *data, uint64_t count,
                                const FrameUniforms *u, char *err, size_t cap) {
    const uint32_t total = (uint32_t)count;
    const ClipRect unused_clip = {0};
    if (upload) {
        [enc setVertexBuffer:upload offset:0 atIndex:0];
    } else {
        [enc setVertexBytes:data length:count * sizeof(*data) atIndex:0];
    }
    [enc setVertexBytes:&total length:sizeof(total) atIndex:3];
    if (bs_tris_stencilled(data, count) || bs_tris_queued(data, count))
        return encode_ordered_runs(enc, device, upload, data, count, u, err, cap);

    uint64_t n_op = 0, n_bl = 0;
    if (!partition_triangles(data, count, &n_op, &n_bl, err, cap)) return false;


    if (n_bl == 0) {
        [enc setRenderPipelineState:g_mr.tri_opaque];
        [enc setDepthStencilState:g_mr.depth_opaque];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:count * 3u];
        return true;
    }
    if (n_op == 0) {
        [enc setRenderPipelineState:g_mr.tri_blend];
        [enc setDepthStencilState:g_mr.depth_blend];
        [enc setFragmentBytes:&unused_clip length:sizeof(unused_clip) atIndex:2];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:count * 3u];
        return true;
    }

    const size_t idx_bytes = (size_t)count * sizeof(uint32_t);
    id<MTLBuffer> idx_buf = nil;
    if (idx_bytes > BS_SH_INLINE_BYTES) {
        idx_buf = [device newBufferWithBytes:g_mr.idx_scratch length:idx_bytes options:MTLResourceStorageModeShared];
        if (!idx_buf) {
            bs_err_set(err, cap, "failed allocating triangle index upload");
            return false;
        }
    }

    [enc setRenderPipelineState:g_mr.tri_opaque_idx];
    [enc setDepthStencilState:g_mr.depth_opaque];
    if (idx_buf) {
        [enc setVertexBuffer:idx_buf offset:0 atIndex:2];
    } else {
        [enc setVertexBytes:g_mr.idx_scratch length:n_op * sizeof(uint32_t) atIndex:2];
    }
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:n_op * 3u];

    [enc setRenderPipelineState:g_mr.tri_blend_idx];
    [enc setDepthStencilState:g_mr.depth_blend];
    if (idx_buf) {
        [enc setVertexBuffer:idx_buf offset:n_op * sizeof(uint32_t) atIndex:2];
    } else {
        [enc setVertexBytes:g_mr.idx_scratch + n_op length:n_bl * sizeof(uint32_t) atIndex:2];
    }
    [enc setFragmentBytes:&unused_clip length:sizeof(unused_clip) atIndex:2];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:n_bl * 3u];
    return true;
}

bool bs_mesh_upload(BsLayerMesh *mesh, const TriInst *tris, uint64_t count, float scale, char *err, size_t cap) {
    if (!tris || count <= BS_UI_TRIS || count > BS_PROJECT_TRIS || (scale != 1.0f && scale != 2.0f && scale != 4.0f)) {
        bs_err_set(err, cap, "oversized project mesh requires 4097..1048576 triangles on a 1x, 2x or 4x canvas");
        return false;
    }
    for (uint64_t i = 0; i < count; ++i) {
        if (tris[i].meta[0] != UINT32_MAX || (tris[i].meta[1] & (BS_UI_OVERLAY | BS_TRI_QUEUED_RUN))) {
            bs_err_set(err, cap, "oversized project mesh cannot contain clipped, overlay, stroke or skin triangles");
            return false;
        }
    }
    const size_t bytes = count * sizeof(TriInst);
    if (!bs_shared_buf_ensure(&mesh->buffer, bytes)) {
        bs_err_set(err, cap, "failed allocating the oversized project triangle buffer");
        return false;
    }
    memcpy(mesh->buffer.contents, tris, bytes);
    mesh->count = (uint32_t)count;
    mesh->scale = scale;
    return true;
}

bool bs_batch_raster(id<MTLCommandBuffer> cb, id<MTLTexture> target,
                     const QuadInst *quads, uint64_t nq, const TriInst *tris, uint64_t nt,
                     float scale, char *err, size_t cap) {
    if ((nq || nt) && !ensure_pipelines(target.device, target.pixelFormat, err, cap)) return false;

    if (nt == 0) {
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
        if (!enc) {
            bs_err_set(err, cap, "creating shutter raster encoder");
            return false;
        }
        if (nq) {
            const FrameUniforms u = { { (float)target.width / scale, (float)target.height / scale }, scale, 0 };
            const ClipRect unused_clip = {0}; // quad_fs binding 2; cv_batchable rejects UI_FLAG_CLIP_INDEX
            [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
            [enc setFragmentBytes:&u length:sizeof(u) atIndex:1];
            bind_target_px(enc, target);
            [enc setRenderPipelineState:g_mr.quad_1x];
            [enc setVertexBytes:quads length:nq * sizeof(*quads) atIndex:0];
            [enc setFragmentBytes:quads length:nq * sizeof(*quads) atIndex:0];
            [enc setFragmentBytes:&unused_clip length:sizeof(unused_clip) atIndex:2];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:nq];
        }
        [enc endEncoding];
        return true;
    }

    if (!ensure_msaa_targets(target.device, (uint32_t)target.width, (uint32_t)target.height,
                             target.pixelFormat, false, err, cap)) return false;

    id<MTLBuffer> quad_buf = nil;
    if (nq * sizeof(*quads) > BS_SH_INLINE_BYTES) {
        quad_buf = [target.device newBufferWithBytes:quads length:nq * sizeof(*quads) options:MTLResourceStorageModeShared];
        if (!quad_buf) {
            bs_err_set(err, cap, "allocating shutter quad upload");
            return false;
        }
    }

    // The command buffer retains this copy. Never borrow the UI ring, the
    // grow-only mesh upload or the caller's storage across a deferred submit.
    id<MTLBuffer> upload = nil;
    if (nt > 0) {
        const size_t len = nt * sizeof(*tris);
        if (len > BS_SH_INLINE_BYTES) {
            upload = [target.device newBufferWithBytes:tris length:len options:MTLResourceStorageModeShared];
            if (!upload) {
                bs_err_set(err, cap, "allocating shutter triangle upload");
                return false;
            }
        }
    }

    id<MTLRenderCommandEncoder> enc = mesh_pass(cb, target);
    if (!enc) {
        bs_err_set(err, cap, "creating shutter raster encoder");
        return false;
    }
    const FrameUniforms u = { { (float)target.width / scale, (float)target.height / scale }, scale, 0 };
    [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
    [enc setFragmentBytes:&u length:sizeof(u) atIndex:1];
    bind_target_px(enc, target);
    if (nq) {
        const ClipRect unused_clip = {0};
        [enc setRenderPipelineState:g_mr.quad_4x];
        [enc setDepthStencilState:g_mr.depth_none];
        if (quad_buf) {
            [enc setVertexBuffer:quad_buf offset:0 atIndex:0];
            [enc setFragmentBuffer:quad_buf offset:0 atIndex:0];
        } else {
            [enc setVertexBytes:quads length:nq * sizeof(*quads) atIndex:0];
            [enc setFragmentBytes:quads length:nq * sizeof(*quads) atIndex:0];
        }
        [enc setFragmentBytes:&unused_clip length:sizeof(unused_clip) atIndex:2];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:nq];
    }
    const bool ok = encode_triangles_hw(enc, target.device, upload, tris, nt, &u, err, cap);
    [enc endEncoding];
    return ok;
}

bool bs_mesh_encode(BsLayerMesh *mesh, id<MTLCommandBuffer> cb, id<MTLTexture> target, char *err, size_t cap) {
    if (target.pixelFormat != bs_canvas_format(BS_CANVAS_UI) || target.sampleCount != 1 ||
        target.device != mesh->buffer.device) {
        bs_err_set(err, cap, "unexpected oversized project triangle target");
        return false;
    }
    if (!ensure_pipelines(target.device, target.pixelFormat, err, cap)) return false;
    if (!ensure_msaa_targets(target.device, (uint32_t)target.width, (uint32_t)target.height,
                             target.pixelFormat, true, err, cap)) return false;

    id<MTLRenderCommandEncoder> enc = mesh_pass(cb, g_mr.mesh_resolve);
    if (!enc) {
        bs_err_set(err, cap, "failed creating the oversized project triangle encoder");
        return false;
    }
    const FrameUniforms u = { { (float)target.width / mesh->scale, (float)target.height / mesh->scale }, mesh->scale, 0 };
    [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
    [enc setFragmentBytes:&u length:sizeof(u) atIndex:1];
    bind_target_px(enc, target);
    const bool ok = encode_triangles_hw(enc, target.device, mesh->buffer, (const TriInst *)mesh->buffer.contents, mesh->count, &u, err, cap);
    [enc endEncoding];
    if (!ok) return false;

    MTLRenderPassDescriptor *comp = [MTLRenderPassDescriptor renderPassDescriptor];
    comp.colorAttachments[0].texture = target;
    comp.colorAttachments[0].loadAction = MTLLoadActionLoad;
    comp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> cenc = [cb renderCommandEncoderWithDescriptor:comp];
    if (!cenc) {
        bs_err_set(err, cap, "failed creating the oversized project composite encoder");
        return false;
    }
    [cenc setRenderPipelineState:g_mr.blit_over];
    [cenc setFragmentTexture:g_mr.mesh_resolve atIndex:0];
    [cenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [cenc endEncoding];
    mesh->draw = cb;
    return true;
}

// The UI's offscreen wait can time out and its return value is just elapsed time.
// Check this draw before reusing the shared upload, including on an aborted frame.
bool bs_mesh_complete(BsLayerMesh *mesh, char *err, size_t cap) {
    id<MTLCommandBuffer> draw = mesh->draw;
    mesh->draw = nil;
    char msg[BS_ERR_CAP];
    if (bs_metal_wait(draw, "oversized project triangle submission did not complete", msg, sizeof(msg))) return true;
    if (err && cap > 0u && !err[0]) bs_err_set(err, cap, msg);
    return false;
}

bool bs_skin_encode(const BsSkinMesh *mesh, const BsSkinRing *ring, uint32_t slot,
                    uint32_t char_count, float boil_amp,
                    id<MTLCommandBuffer> cb, id<MTLTexture> target,
                    char *err, size_t cap) {
    if (!mesh || !ring || !mesh->vertex_buf || !mesh->index_buf || slot >= BS_SKIN_RING_SLOTS || char_count == 0u || !cb || !target) {
        bs_err_set(err, cap, "invalid instanced skin encode arguments");
        return false;
    }
    if (!ensure_pipelines(target.device, target.pixelFormat, err, cap)) return false;
    if (!ensure_msaa_targets(target.device, (uint32_t)target.width, (uint32_t)target.height,
                             target.pixelFormat, false, err, cap)) return false;

    id<MTLRenderCommandEncoder> enc = mesh_pass(cb, target);
    if (!enc) {
        bs_err_set(err, cap, "failed creating instanced skin render encoder");
        return false;
    }
    const FrameUniforms u = { { (float)target.width, (float)target.height }, 1.0f, 0 };
    const uint32_t stride = mesh->max_part_z + 1u;
    const BsSkinDraw d = {
        .mesh = mesh,
        .bone_buf = ring->bone_slots[slot],
        .header_buf = ring->header_slots[slot],
        .uniforms = { char_count * stride, stride, boil_amp, 0u },
        .instance_count = char_count,
    };
    [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
    bind_target_px(enc, target);
    draw_skin(enc, &d, &u);
    [enc endEncoding];
    return true;
}

#pragma GCC visibility pop

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_mesh_attachment(uint64_t *out, uint64_t len) {
    pthread_mutex_lock(&bs_cv_mu);
    const bool ok = out && len >= 3u && g_mr.msaa_depth;
    if (ok) {
        out[0] = g_mr.msaa_depth.pixelFormat;
        out[1] = g_mr.msaa_depth.storageMode;
        out[2] = g_mr.msaa_depth.allocatedSize;
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok ? 1uLL : 0uLL;
}
