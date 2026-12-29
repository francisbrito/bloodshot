// The encoder's side of zero-copy capture on macOS. The post-pass canvas (canvas_mac.m) renders a
// finished frame straight into an IOSurface-backed pixel buffer from the encoder's pool, so no
// pixel ever crosses to the CPU:
//
//   `bs_av_stage_target`              a fresh pool buffer, as the frame's output texture.
//   `bs_av_mark_captured`             the canvas finished (or failed) the staged buffer.
//   `bloodshot_av_commit_captured`  appends the captured buffer as the next video frame.
//   `bloodshot_av_repeat_last`      appends the previous captured buffer again (a still).
//
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "avwriter_internal.h"
#import "canvas_internal.h"

#import "media_shared.h"
#import <IOSurface/IOSurface.h>
#import <CommonCrypto/CommonDigest.h>
#include <unistd.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

static _Atomic uint32_t g_capture_max_in_flight = 0u;
static _Atomic uint32_t g_capture_pace_us = 0u;

BLOODSHOT_EXPORT void bloodshot_capture_set_pacing(uint32_t max_in_flight, uint32_t pace_us) {
    if (max_in_flight > BS_AV_RING_MAX) max_in_flight = BS_AV_RING_MAX;
    atomic_store(&g_capture_max_in_flight, max_in_flight);
    atomic_store(&g_capture_pace_us, pace_us);
}

BLOODSHOT_EXPORT void bloodshot_capture_pace_yield(void) {
    const uint32_t us = atomic_load(&g_capture_pace_us);
    if (us > 0u) usleep(us);
}

uint32_t bs_capture_max_in_flight(void) {
    const uint32_t v = atomic_load(&g_capture_max_in_flight);
    if (v >= 1u && v <= BS_AV_RING_MAX) return v;
    return bloodshot_av_gui_available() != 0uLL ? 2u : 3u;
}

uint32_t bs_capture_pace_us(void) {
    return atomic_load(&g_capture_pace_us);
}

// FFmpeg RGB48LE capture. The canvas asks for a target before the first
// draw tells us if it will receive a plain BGRA blit, a display grade, or
// a linear plate. Keep one compatible UI target and its 16-bit signal.
// Access is serialized by bs_cv_mu; high slot numbers cannot alias an AV
// session. Reuse a completed signal for stills, never a pending frame.
enum { RGB_BASE = 128, RGB_SLOTS = 16 };
typedef struct {
    uint64_t generation;
    id<MTLTexture> ui, srgb, signal;
    id<MTLBuffer> pixels;
    size_t stride;
    bool captured;
} RgbCapture;
static RgbCapture rgb_slots[RGB_SLOTS];

static RgbCapture *rgb_slot(uint64_t handle) {
    uint32_t index;
    uint64_t gen;
    if (!bs_handle_split(handle, RGB_BASE + RGB_SLOTS, &index, &gen) || index < RGB_BASE) return NULL;
    RgbCapture *c = &rgb_slots[index-RGB_BASE];
    return c->pixels && gen == c->generation ? c : NULL;
}

static bool rgb_alloc(RgbCapture *c, uint32_t w, uint32_t h) {
    // A second mip distinguishes the deferred UI target from all one-level
    // canvas outputs in cinema_resolve. Use only level zero for the picture.
    MTLTextureUsage usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead |
                            MTLTextureUsageRenderTarget | MTLTextureUsagePixelFormatView;
    MTLTextureDescriptor *ui = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                             width:w height:h mipmapped:NO];
    ui.storageMode = MTLStorageModeShared;
    ui.usage = usage;
    ui.mipmapLevelCount = 2;
    c->ui = [bs_metal_device() newTextureWithDescriptor:ui];
    c->srgb = [c->ui newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB
                                      textureType:MTLTextureType2D levels:NSMakeRange(0,1) slices:NSMakeRange(0,1)];
    if (!c->srgb) return false;
    // R16Unorm is the native tightly interleaved RGB48LE stream. Split
    // very wide rows over three texture rows to stay within Metal's limit.
    uint32_t cols = w <= 16384/3 ? w*3 : w, rows = w <= 16384/3 ? h : h*3;
    id<MTLDevice> dev = bs_metal_device();
    const MTLPixelFormat fmt = MTLPixelFormatR16Unorm;
    const NSUInteger align = [dev minimumLinearTextureAlignmentForPixelFormat:fmt];
    if (!align) return false;
    c->stride = (cols*2 + align-1)/align*align;
    if (!bs_shared_buf_ensure(&c->pixels,c->stride*rows)) return false;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                            width:cols height:rows mipmapped:NO];
    td.usage = MTLTextureUsageShaderWrite;
    td.storageMode = MTLStorageModeShared;
    c->signal = [c->pixels newTextureWithDescriptor:td offset:0 bytesPerRow:c->stride];
    return c->signal != nil;
}

uint64_t bs_rgb16_open(uint32_t w, uint32_t h) {
    if (!w || !h || (w == 1 && h == 1) || w > 16384 || h > 16384 || (w > 16384/3 && h > 16384/3)) return 0;
    uint64_t handle = 0;
    pthread_mutex_lock(&bs_cv_mu);
    @autoreleasepool {
        for (uint32_t i = 0; i < RGB_SLOTS; ++i) {
            RgbCapture *c = &rgb_slots[i];
            if (c->pixels) continue;
            if (rgb_alloc(c,w,h)) {
                c->generation = bs_handle_next_gen(c->generation);
                handle = bs_handle_make(RGB_BASE+i,c->generation);
            } else *c = (RgbCapture){ .generation = c->generation };
            break;
        }
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return handle;
}

bool bs_rgb16_close(uint64_t handle) {
    if ((handle & 255) <= RGB_BASE || (handle & 255) > RGB_BASE + RGB_SLOTS) return false;
    pthread_mutex_lock(&bs_cv_mu);
    RgbCapture *c = rgb_slot(handle);
    if (c) *c = (RgbCapture){ .generation = c->generation };
    pthread_mutex_unlock(&bs_cv_mu);
    return c != NULL;
}

uint64_t bs_raw_capture_open(uint64_t codec_id, uint32_t w, uint32_t h) {
    if (codec_id == BS_AV_CAPTURE_RGB48) return bs_rgb16_open(w, h);
    if (codec_id == BS_AV_CAPTURE_YUV420P) return bs_yuv420_open(w, h);
    return 0;
}

bool bs_raw_capture_close(uint64_t handle) {
    bool ok = false;
    if (bs_yuv420_close(handle, false, &ok)) return true;
    return bs_rgb16_close(handle);
}

bool bs_raw_capture_abort(uint64_t handle) {
    bool ok = false;
    if (bs_yuv420_close(handle, true, &ok)) return true;
    return bs_rgb16_close(handle);
}

// For a genuinely byte-sourced frame only: decode sRGB and change the
// transfer to Rec.709. This path never handles a graded linear negative.
static void rgb_bytes(const uint8_t *bgra, uint8_t *dst, size_t count) {
    static dispatch_once_t once;
    static uint16_t lut[256];
    dispatch_once(&once, ^{
        for (int i=0; i<256; ++i) {
            double s = i/255.0;
            double x = s <= .04045 ? s/12.92 : pow((s+.055)/1.055,2.4);
            double v = x < .0180539685 ? 4.5*x : 1.099296827*pow(x,.45)-.099296827;
            lut[i] = (uint16_t)lround(65535*v);
        }
    });
    // A canvas row can expand in place in the larger RGB48 signal buffer.
    for (size_t i=count; i-- > 0;) {
        uint16_t rgb[3] = {lut[bgra[4*i+2]],lut[bgra[4*i+1]],lut[bgra[4*i]]};
        memcpy(dst+6*i,rgb,sizeof(rgb));
    }
}

static bool rgb_resolve(RgbCapture *c, const BsCanvas *cv) {
    const uint32_t w = (uint32_t)c->ui.width, h = (uint32_t)c->ui.height;
    if (cv->av.dst != c->ui || w != cv->width || h != cv->height) return false;
    // Recover the original inputs, never the 8-bit display resolve. With
    // a shutter, both scene and title integral already live in HDR textures.
    id<MTLTexture> src = c->srgb, ink = nil;
    if (cv->linear) {
        src = cv->blur_on ? cv->blur_accum : cv->exposure.plate.tex;
        ink = cv->blur_on ? cv->exposure.ink_sum : c->srgb;
        if (!src || !ink) return false;
    }
    bool separate = cv->trace.count && !cv->trace.camera[65] && cv->trace.camera[66] > 0;
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    char err[BS_ERR_CAP] = {0};
    bool noop = false;
    if (!bs_cinema_encode_tex(cb,src,ink,c->signal,w,h,cv->cinema_params,cv->cinema_seed,
                              separate,&noop,err,sizeof(err))) {
        bs_av_set_error(err);
        return false;
    }
    if (!noop) {
        if (bs_metal_finish(cb,"RGB48 grade",err,sizeof(err))) return true;
        bs_av_set_error(err);
        return false;
    }
    // An ungraded canvas is byte-sourced. One bulk transfer, then expand
    // in place and account for Metal alignment on wrapped rows.
    const size_t parts = c->signal.height / h;
    const size_t pitch = c->stride*parts;
    const size_t bytes = c->signal.width*2;
    uint8_t *base = c->pixels.contents;
    [c->ui getBytes:base bytesPerRow:pitch fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];
    for (uint32_t y=0; y<h; ++y) {
        uint8_t *row = base + y*pitch;
        rgb_bytes(row,row,w);
        for (size_t j = parts - 1; j > 0; --j) {
            memmove(row + j * c->stride, row + j * bytes, bytes);
        }
    }
    return true;
}

// The normal receipt is 64 hex bytes. A wide encoder can request the
// corresponding raw samples after that header in the same call. A direct
// write_frame supplies BGRA; a canvas capture supplies its staged signal.
static bool rgb_receipt(uint64_t handle, const uint8_t *bgra, uint64_t length,
                        uint8_t *out, uint64_t capacity, uint8_t *digest) {
    pthread_mutex_lock(&bs_cv_mu);
    RgbCapture *c = rgb_slot(handle);
    const size_t count = c ? c->ui.width*c->ui.height : 0;
    const bool payload = capacity == 64 + count*6;
    bool ok = false;
    if (payload && count && bgra && length >= 4*count) {
        rgb_bytes(bgra,out+64,count);
        ok = CC_SHA256(out+64,(CC_LONG)(6*count),digest) != NULL;
    } else if (c && c->captured && (capacity == 64 || payload)) {
        CC_SHA256_CTX ctx;
        ok = CC_SHA256_Init(&ctx);
        const size_t row = c->signal.width*2;
        for (size_t y=0; ok && y<c->signal.height; ++y) {
            const uint8_t *p = (uint8_t *)c->pixels.contents+y*c->stride;
            if (payload) memcpy(out+64+y*row,p,row);
            ok = CC_SHA256_Update(&ctx,p,(CC_LONG)row);
        }
        if (ok) ok = CC_SHA256_Final(digest,&ctx);
    }
    pthread_mutex_unlock(&bs_cv_mu);
    return ok;
}

// What each `BsOutput` is to CoreVideo, and its planes to Metal. The second plane is half size.
typedef struct {
    OSType pixels;
    MTLPixelFormat plane[2];
    uint32_t bytes;  // of a plane's row, per pixel of picture width
} BsAvLayout;

static BsAvLayout av_layout(BsOutput output) {
    switch (output) {
    case BS_OUT_420_8:
        return (BsAvLayout){
            kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
            { MTLPixelFormatR8Unorm, MTLPixelFormatRG8Unorm },
            1u,
        };
    case BS_OUT_420_10:
        return (BsAvLayout){
            kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
            { MTLPixelFormatR16Unorm, MTLPixelFormatRG16Unorm },
            2u,
        };
    case BS_OUT_444_16: return (BsAvLayout){ kCVPixelFormatType_4444AYpCbCr16, { MTLPixelFormatRGBA16Unorm }, 8u };
    case BS_OUT_BGRA8: break;
    }
    return (BsAvLayout){ kCVPixelFormatType_32BGRA, { MTLPixelFormatBGRA8Unorm }, 4u };
}

OSType bs_av_pixel_format(BsOutput output) { return av_layout(output).pixels; }

// Plane `plane` of an encoder buffer as a writable texture.
static id<MTLTexture> av_plane(IOSurfaceRef surf, MTLPixelFormat format, NSUInteger plane) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                  width:IOSurfaceGetWidthOfPlane(surf, plane)
                                                                                 height:IOSurfaceGetHeightOfPlane(surf, plane)
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeShared;
    return [bs_metal_device() newTextureWithDescriptor:td iosurface:surf plane:plane];
}

static id<MTLTexture> av_plane_cached(CVMetalTextureCacheRef cache, CVPixelBufferRef pb, IOSurfaceRef surf,
                                      MTLPixelFormat format, NSUInteger plane, CVMetalTextureRef *out_cv) {
    *out_cv = NULL;
    if (cache) {
        const size_t pw = CVPixelBufferIsPlanar(pb)
            ? CVPixelBufferGetWidthOfPlane(pb, plane)
            : CVPixelBufferGetWidth(pb);
        const size_t ph = CVPixelBufferIsPlanar(pb)
            ? CVPixelBufferGetHeightOfPlane(pb, plane)
            : CVPixelBufferGetHeight(pb);
        NSDictionary *attrs = @{
            (NSString *)kCVMetalTextureUsage: @(MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget),
        };
        CVMetalTextureRef cv_tex = NULL;
        CVReturn r = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault, cache, pb, (__bridge CFDictionaryRef)attrs, format, pw, ph, plane, &cv_tex);
        if (r == kCVReturnSuccess && cv_tex) {
            id<MTLTexture> tex = CVMetalTextureGetTexture(cv_tex);
            if (tex) {
                *out_cv = cv_tex;
                return tex;
            }
            CFRelease(cv_tex);
        }
    }
    return av_plane(surf, format, plane);
}

static void release_ring_slot(BsAvRingSlot *slot) {
    if (slot->cv_tex[0]) { CFRelease(slot->cv_tex[0]); slot->cv_tex[0] = NULL; }
    if (slot->cv_tex[1]) { CFRelease(slot->cv_tex[1]); slot->cv_tex[1] = NULL; }
    if (slot->pb) { CVPixelBufferRelease(slot->pb); slot->pb = NULL; }
    slot->gpu_done = nil;
    slot->gpu_failed = false;
    slot->captured = false;
}

static void release_staged(BsAvWriter *s) {
    if (s->has_staged) {
        BsAvRingSlot *slot = &s->ring[s->staged_idx];
        if (slot->gpu_done) dispatch_semaphore_wait(slot->gpu_done, DISPATCH_TIME_FOREVER);
        release_ring_slot(slot);
        s->has_staged = false;
        s->staged_pb = NULL;
        s->capture_ok = false;
        if (s->in_flight_sem) dispatch_semaphore_signal(s->in_flight_sem);
    } else if (s->staged_pb) {
        CVPixelBufferRelease(s->staged_pb);
        s->staged_pb = NULL;
        s->capture_ok = false;
    }
}

void bs_av_drain_async(BsAvWriter *s) {
    if (s && s->encode_group) {
        dispatch_group_wait(s->encode_group, DISPATCH_TIME_FOREVER);
    }
}

void bs_av_capture_release(BsAvWriter *s) {
    bs_av_drain_async(s);
    release_staged(s);
    for (uint32_t i = 0; i < BS_AV_RING_MAX; ++i) {
        release_ring_slot(&s->ring[i]);
    }
    if (s->last_pb) {
        CVPixelBufferRelease(s->last_pb);
        s->last_pb = NULL;
    }
}

bool bs_av_stage_target(uint64_t av_handle, BsAvTarget *target, char *err_buf, size_t err_cap) {
    *target = (BsAvTarget){0};
    if (bs_yuv420_stage(av_handle, target)) return true;
    RgbCapture *rgb = rgb_slot(av_handle);
    if (rgb) {
        rgb->captured = false;
        target->dst = rgb->ui;
        return true;
    }
    BsAvWriter *s = bs_av_slot_acquire(av_handle);
    id<MTLDevice> dev = bs_metal_device();
    if (!s || s->failed || atomic_load(&s->async_failed) || !dev) {
        bs_av_slot_release(s);
        bs_err_set(err_buf, err_cap, "invalid AVAssetWriter handle or Metal device for the GPU canvas output");
        return false;
    }
    release_staged(s);
    if (s->in_flight_sem) dispatch_semaphore_wait(s->in_flight_sem, DISPATCH_TIME_FOREVER);
    if (s->failed || atomic_load(&s->async_failed)) {
        if (s->in_flight_sem) dispatch_semaphore_signal(s->in_flight_sem);
        bs_av_slot_release(s);
        bs_err_set(err_buf, err_cap, "AVAssetWriter async encode failed on a prior frame");
        return false;
    }
    CVPixelBufferRef pb = NULL;
    @autoreleasepool {
        pb = bs_av_alloc_pixel_buffer(s, true);
    }
    IOSurfaceRef surf = pb ? CVPixelBufferGetIOSurface(pb) : NULL;
    if (!surf) {
        const bool had_pb = (pb != NULL);
        if (pb) CVPixelBufferRelease(pb);
        s->failed = true;
        if (s->in_flight_sem) dispatch_semaphore_signal(s->in_flight_sem);
        bs_av_slot_release(s);
        if (had_pb) {
            const char *no_surf = "staged CVPixelBuffer from AVAssetWriter pool has no backing IOSurface";
            bs_av_set_error(no_surf);
            bs_err_set(err_buf, err_cap, no_surf);
        } else {
            char detail[512] = {0};
            const uint64_t dn = bloodshot_av_last_error((uint8_t *)detail, sizeof(detail) - 1u);
            detail[dn] = '\0';
            if (dn > 0u) {
                char msg[768];
                snprintf(msg, sizeof(msg),
                    "failed staging an IOSurface CVPixelBuffer from the AVAssetWriter pool: %s", detail);
                bs_err_set(err_buf, err_cap, msg);
            } else {
                bs_err_set(err_buf, err_cap, "failed staging an IOSurface CVPixelBuffer from the AVAssetWriter pool");
            }
        }
        return false;
    }
    const BsAvLayout layout = av_layout(s->output);
    const uint32_t idx = s->stage_slot;
    s->stage_slot = (idx + 1u) % BS_AV_RING_MAX;
    BsAvRingSlot *slot = &s->ring[idx];
    release_ring_slot(slot);
    slot->pb = pb;
    target->output = s->output;
    target->straight_alpha = s->straight_alpha;
    target->yuv_frame = s->capture_frame_ix;
    target->dst = av_plane_cached(s->tex_cache, pb, surf, layout.plane[0], 0, &slot->cv_tex[0]);
    if (layout.plane[1] != MTLPixelFormatInvalid) {
        target->chroma = av_plane_cached(s->tex_cache, pb, surf, layout.plane[1], 1, &slot->cv_tex[1]);
    }
    const bool ok = target->dst && (target->chroma || layout.plane[1] == MTLPixelFormatInvalid);
    if (!ok) {
        *target = (BsAvTarget){0};
        release_ring_slot(slot);
        s->failed = true;
        if (s->in_flight_sem) dispatch_semaphore_signal(s->in_flight_sem);
        const char *wrap_err = "failed wrapping the staged CVPixelBuffer's IOSurface as a Metal texture";
        bs_av_set_error(wrap_err);
        bs_err_set(err_buf, err_cap, wrap_err);
    } else {
        s->staged_idx = idx;
        s->staged_pb = pb;
        s->has_staged = true;
        s->capture_ok = false;
    }
    bs_av_slot_release(s);
    return ok;
}

bool bs_av_is_async_handle(uint64_t av_handle) {
    if (!av_handle) return false;
    if (bs_yuv420_is_handle(av_handle)) return true;
    const uint64_t low = av_handle & 0xFFuLL;
    return low > 0uLL && low <= 16uLL;
}

bool bs_av_attach_cb(uint64_t av_handle, id<MTLCommandBuffer> cb) {
    if (!av_handle || !cb) return false;
    if (bs_yuv420_is_handle(av_handle)) return bs_yuv420_attach_cb(av_handle, cb);
    if ((av_handle & 255) > RGB_BASE) return false;
    BsAvWriter *s = bs_av_slot_acquire(av_handle);
    if (!s || !s->has_staged) {
        bs_av_slot_release(s);
        return false;
    }
    BsAvRingSlot *slot = &s->ring[s->staged_idx];
    dispatch_semaphore_t done_sem = dispatch_semaphore_create(0);
    slot->gpu_done = done_sem;
    slot->gpu_failed = false;
    bool *failed_ptr = &slot->gpu_failed;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status != MTLCommandBufferStatusCompleted || done.error != nil) {
            *failed_ptr = true;
            bs_av_set_error_ns(@"Metal capture command buffer failed", done.error);
        }
        dispatch_semaphore_signal(done_sem);
    }];
    bs_av_slot_release(s);
    return true;
}

// Only the canvas calls this, under its post-pass lock. Both textures are unorm views:
// the table is indexed by the exact stored bytes, without hardware sRGB decoding.
bool bs_av_encode_straight(id<MTLCommandBuffer> cb, id<MTLTexture> src_unorm, id<MTLTexture> dst_unorm,
                           bool need_buf_barrier, char *err_buf, size_t err_cap) {
    static id<MTLComputePipelineState> pipeline;
    static id<MTLBuffer> lut;
    if (!pipeline) {
        NSString *source = @
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "kernel void av_straight(texture2d<float, access::read> src [[texture(0)]],\n"
        "                        texture2d<float, access::write> dst [[texture(1)]],\n"
        "                        device const uchar *lut [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
        "    float4 rgba = src.read(p);\n"
        "    if (rgba.a == 0.0f) rgba.rgb = 0.0f;\n"
        "    else if (rgba.a < 1.0f) {\n"
        "        uint4 q = uint4(rgba * 255.0f + 0.5f);\n"
        "        device const uchar *row = lut + q.a * 256u;\n"
        "        rgba.rgb = float3(row[q.r], row[q.g], row[q.b]) / 255.0f;\n"
        "    }\n"
        "    dst.write(rgba, p);\n"
        "}\n";
        pipeline = bs_metal_compile_pipeline(source, @"av_straight", err_buf, err_cap);
        if (!pipeline) return false;
    }
    if (!lut) {
        lut = [bs_metal_device() newBufferWithBytes:bs_av_straight_lut() length:256 * 256 options:MTLResourceStorageModeShared];
        if (!lut) {
            bs_err_set(err_buf, err_cap, "failed allocating ProRes straight-alpha table");
            return false;
        }
    }
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "ProRes straight alpha", err_buf, err_cap);
    if (!ce) return false;
    if (need_buf_barrier) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    [ce setComputePipelineState:pipeline];
    [ce setTexture:src_unorm atIndex:0];
    [ce setTexture:dst_unorm atIndex:1];
    [ce setBuffer:lut offset:0 atIndex:0];
    return bs_metal_dispatch(ce, src_unorm.width, src_unorm.height);
}

bool bs_av_linear_receipt(uint64_t av_handle, uint32_t w, uint32_t h, bool verify, char *err_buf, size_t err_cap) {
    if (!av_handle || !w || !h || bs_yuv420_is_handle(av_handle) || (av_handle & 255) > RGB_BASE) return false;
    BsAvWriter *s = bs_av_slot_acquire(av_handle);
    CVPixelBufferRef pb = (s && !s->failed && s->output == BS_OUT_BGRA8 && !s->straight_alpha &&
                           s->width == w && s->height == h) ? s->staged_pb : NULL;
    if (!pb || CVPixelBufferIsPlanar(pb)) {
        bs_av_slot_release(s);
        if (verify && err_buf && err_cap > 0u && !err_buf[0])
            bs_err_set(err_buf, err_cap, "GPU canvas linear resolve missing staged AVAssetWriter pixel buffer");
        return false;
    }
    const CVPixelBufferLockFlags flags = verify ? kCVPixelBufferLock_ReadOnly : 0;
    if (CVPixelBufferLockBaseAddress(pb, flags) != kCVReturnSuccess) {
        bs_av_slot_release(s);
        if (verify && err_buf && err_cap > 0u && !err_buf[0])
            bs_err_set(err_buf, err_cap, "GPU canvas could not lock staged AVAssetWriter pixel buffer for receipt");
        return false;
    }
    uint8_t *base = (uint8_t *)CVPixelBufferGetBaseAddress(pb);
    const size_t stride = CVPixelBufferGetBytesPerRow(pb);
    bool ok = base != NULL && stride >= (size_t)w * 4u;
    if (ok) {
        const uint32_t xs[2] = { 0u, w - 1u };
        const uint32_t ys[2] = { 0u, h - 1u };
        for (unsigned yi = 0u; ok && yi < 2u; ++yi) {
            for (unsigned xi = 0u; ok && xi < 2u; ++xi) {
                uint8_t *alpha = base + (size_t)ys[yi] * stride + (size_t)xs[xi] * 4u + 3u;
                if (!verify) {
                    *alpha = 0u;
                } else if (*alpha != 255u) {
                    if (err_buf && err_cap > 0u && !err_buf[0]) {
                        snprintf(err_buf, err_cap,
                                 "GPU canvas linear resolve left (%u,%u) unwritten (%ux%u)",
                                 xs[xi], ys[yi], w, h);
                    }
                    ok = false;
                }
            }
        }
    } else if (verify && err_buf && err_cap > 0u && !err_buf[0]) {
        bs_err_set(err_buf, err_cap, "GPU canvas staged AVAssetWriter pixel buffer has invalid layout");
    }
    if (CVPixelBufferUnlockBaseAddress(pb, flags) != kCVReturnSuccess) {
        if (verify && err_buf && err_cap > 0u && !err_buf[0])
            bs_err_set(err_buf, err_cap, "GPU canvas could not unlock staged AVAssetWriter pixel buffer");
        ok = false;
    }
    bs_av_slot_release(s);
    return ok;
}

void bs_av_mark_captured(uint64_t av_handle, bool ok) {
    if (bs_yuv420_mark(av_handle, ok)) return;
    RgbCapture *rgb = rgb_slot(av_handle);
    if (rgb) {
        @autoreleasepool {
            rgb->captured = ok && rgb_resolve(rgb,&bs_cv_canvases[bs_cv_selected]);
        }
        return;
    }
    BsAvWriter *s = bs_av_slot_acquire(av_handle);
    if (!s) return;
    if (ok && s->has_staged) {
        s->ring[s->staged_idx].captured = true;
        s->capture_ok = true;
        s->capture_frame_ix += 1u;
    } else {
        release_staged(s);
    }
    bs_av_slot_release(s);
}

// Opt-in proof of the pixels going to the encoder, including any alpha
// conversion. Never hash IOSurface row padding, metadata or codec output.
BLOODSHOT_EXPORT uint64_t bloodshot_encoder_sha256(uint64_t handle, const uint8_t *bgra, uint64_t length,
                                                uint8_t *hex, uint64_t capacity) {
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    if (!hex || capacity < 2 * sizeof(digest)) return 0;
    if (!handle) {
        if (!bgra || !length || length > UINT32_MAX || !CC_SHA256(bgra, (CC_LONG)length, digest)) return 0;
    } else if (bs_yuv420_is_handle(handle)) {
        if (!bs_yuv420_receipt(handle, digest)) return 0;
    } else if ((handle & 255) > RGB_BASE) {
        if (!rgb_receipt(handle,bgra,length,hex,capacity,digest)) return 0;
    } else {
        BsAvWriter *s = bs_av_slot_acquire(handle);
        if (s && s->has_staged && s->ring[s->staged_idx].gpu_done) {
            dispatch_semaphore_wait(s->ring[s->staged_idx].gpu_done, DISPATCH_TIME_FOREVER);
            s->ring[s->staged_idx].gpu_done = nil;
        }
        CVPixelBufferRef pb = s && s->capture_ok ? s->staged_pb : NULL;
        if (!pb || CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
            bs_av_slot_release(s);
            return 0;
        }
        // A half-size plane of pairs has rows as long as the first plane's.
        const size_t row = av_layout(s->output).bytes * (size_t)s->width;
        const size_t planes = CVPixelBufferIsPlanar(pb) ? CVPixelBufferGetPlaneCount(pb) : 1;
        CC_SHA256_CTX ctx;
        bool ok = row <= UINT32_MAX && CC_SHA256_Init(&ctx);
        for (size_t plane = 0; ok && plane < planes; ++plane) {
            const bool flat = !CVPixelBufferIsPlanar(pb);
            const uint8_t *base = flat ? CVPixelBufferGetBaseAddress(pb) : CVPixelBufferGetBaseAddressOfPlane(pb, plane);
            const size_t stride = flat ? CVPixelBufferGetBytesPerRow(pb) : CVPixelBufferGetBytesPerRowOfPlane(pb, plane);
            ok = base && row <= stride;
            for (size_t y = 0; ok && y < s->height >> plane; ++y) {
                ok = CC_SHA256_Update(&ctx, base + y * stride, (CC_LONG)row);
            }
        }
        if (ok) ok = CC_SHA256_Final(digest, &ctx);
        const bool unlocked = CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) == kCVReturnSuccess;
        bs_av_slot_release(s);
        if (!unlocked || !ok) return 0;
    }
    static const char alphabet[] = "0123456789abcdef";
    for (size_t i = 0; i < sizeof(digest); ++i) {
        hex[i * 2] = alphabet[digest[i] >> 4];
        hex[i * 2 + 1] = alphabet[digest[i] & 15];
    }
    return 1;
}

BLOODSHOT_EXPORT uint64_t bloodshot_av_commit_captured(uint64_t handle) {
    if (bs_yuv420_is_handle(handle)) {
        return bs_yuv420_commit_async(handle) ? 1uLL : 0uLL;
    }
    BsAvWriter *s = bs_av_slot_acquire(handle);
    if (!s || s->failed || atomic_load(&s->async_failed)) {
        bs_av_slot_release(s);
        bs_av_set_error("invalid AVAssetWriter handle in commit_captured");
        return 0uLL;
    }
    if (!s->has_staged) {
        s->failed = true;
        bs_av_slot_release(s);
        bs_av_set_error("the GPU canvas did not capture a frame into the staged CVPixelBuffer");
        return 0uLL;
    }
    const uint32_t idx = s->staged_idx;
    BsAvRingSlot *slot = &s->ring[idx];
    CVPixelBufferRef pb = slot->pb;
    CVMetalTextureRef cv0 = slot->cv_tex[0];
    CVMetalTextureRef cv1 = slot->cv_tex[1];
    dispatch_semaphore_t gpu_done = slot->gpu_done;
    bool *gpu_failed_ptr = &slot->gpu_failed;
    const bool captured = slot->captured && s->capture_ok;
    slot->pb = NULL;
    slot->cv_tex[0] = NULL;
    slot->cv_tex[1] = NULL;
    slot->gpu_done = nil;
    slot->captured = false;
    s->has_staged = false;
    s->staged_pb = NULL;
    s->capture_ok = false;

    if (!captured || !pb) {
        if (gpu_done) dispatch_semaphore_wait(gpu_done, DISPATCH_TIME_FOREVER);
        if (cv0) CFRelease(cv0);
        if (cv1) CFRelease(cv1);
        if (pb) CVPixelBufferRelease(pb);
        if (s->in_flight_sem) dispatch_semaphore_signal(s->in_flight_sem);
        s->failed = true;
        bs_av_slot_release(s);
        bs_av_set_error("the GPU canvas did not capture a frame into the staged CVPixelBuffer");
        return 0uLL;
    }

    dispatch_group_enter(s->encode_group);
    dispatch_async(s->encode_queue, ^{
        @autoreleasepool {
            if (gpu_done) dispatch_semaphore_wait(gpu_done, DISPATCH_TIME_FOREVER);
            if (*gpu_failed_ptr) {
                atomic_store(&s->async_failed, true);
            } else if (!atomic_load(&s->async_failed) && !s->failed) {
                CMTime pts;
                if (!bs_av_frame_ready(s, &pts)) {
                    atomic_store(&s->async_failed, true);
                } else {
                    bs_av_attach_bt709(pb);
                    if (av_layout(s->output).plane[1] != MTLPixelFormatInvalid) {
                        CVBufferSetAttachment(pb, kCVImageBufferChromaLocationTopFieldKey,
                                              kCVImageBufferChromaLocation_Left, kCVAttachmentMode_ShouldPropagate);
                        CVBufferSetAttachment(pb, kCVImageBufferChromaLocationBottomFieldKey,
                                              kCVImageBufferChromaLocation_Left, kCVAttachmentMode_ShouldPropagate);
                    }
                    if (!bs_av_append_frame(s, pb, pts, @"AVAssetWriter appendPixelBuffer failed")) {
                        atomic_store(&s->async_failed, true);
                    } else {
                        // Kept for repeat_last: a held frame is appended again, not redrawn.
                        if (s->last_pb) CVPixelBufferRelease(s->last_pb);
                        s->last_pb = CVPixelBufferRetain(pb);
                    }
                }
            }
            if (cv0) CFRelease(cv0);
            if (cv1) CFRelease(cv1);
            CVPixelBufferRelease(pb);
            if (s->tex_cache && (s->frame_ix & 15) == 0) {
                CVMetalTextureCacheFlush(s->tex_cache, 0);
            }
            if (s->in_flight_sem) dispatch_semaphore_signal(s->in_flight_sem);
            dispatch_group_leave(s->encode_group);
        }
    });
    bs_av_slot_release(s);
    return 1uLL;
}

BLOODSHOT_EXPORT uint64_t bloodshot_av_repeat_last(uint64_t handle) {
    if (bs_yuv420_is_handle(handle)) {
        return bs_yuv420_repeat_async(handle) ? 1uLL : 0uLL;
    }
    BsAvWriter *s = bs_av_slot_acquire(handle);
    if (!s || s->failed || atomic_load(&s->async_failed) || s->capture_frame_ix == 0u) {
        bs_av_slot_release(s);
        bs_av_set_error("invalid AVAssetWriter handle or missing previous frame in repeat_last");
        return 0uLL;
    }
    dispatch_group_enter(s->encode_group);
    dispatch_async(s->encode_queue, ^{
        @autoreleasepool {
            if (!atomic_load(&s->async_failed) && !s->failed) {
                if (!s->last_pb) {
                    atomic_store(&s->async_failed, true);
                    bs_av_set_error("missing previous frame in repeat_last");
                } else {
                    CMTime pts;
                    if (!bs_av_frame_ready(s, &pts) ||
                        !bs_av_append_frame(s, s->last_pb, pts, @"AVAssetWriter appendPixelBuffer (repeat_last) failed")) {
                        atomic_store(&s->async_failed, true);
                    }
                }
            }
            dispatch_group_leave(s->encode_group);
        }
    });
    bs_av_slot_release(s);
    return 1uLL;
}
