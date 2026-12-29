#import "canvas_internal.h"
#import "../vendor/ui/mac/ui_types.h"
#include <stdlib.h>

#pragma GCC visibility push(hidden)

enum { BS_STROKE_POINTS = 262144, BS_STROKE_RUNS = 16384, BS_STROKE_STYLES = 3 };

typedef struct {
    uint32_t first;
    uint32_t count;
    uint32_t style;
    float boil_amp;
    uint32_t boil_step;
    float x0, y0, x1, y1;
} BsStrokeRun;
_Static_assert(sizeof(BsStrokeRun) == 36, "BsStrokeRun: size");

typedef struct {
    StrokePoint *points;
    StrokePoint *scratch;
    BsStrokeRun *runs;
    uint64_t point_count, point_cap;
    uint64_t run_count, run_cap;
} BsStrokeStore;

static BsStrokeStore g_strokes[BS_COMP_MAX + 1];

static bool stroke_reserve(BsStrokeStore *s, uint64_t np, uint64_t nr) {
    if (np > s->point_cap) {
        StrokePoint *points = realloc(s->points, (size_t)np * sizeof(*points));
        if (!points) return false;
        s->points = points;
        StrokePoint *scratch = realloc(s->scratch, (size_t)np * sizeof(*scratch));
        if (!scratch) return false;
        s->scratch = scratch;
        s->point_cap = np;
    }
    if (nr > s->run_cap) {
        BsStrokeRun *runs = realloc(s->runs, (size_t)nr * sizeof(*runs));
        if (!runs) return false;
        s->runs = runs;
        s->run_cap = nr;
    }
    return true;
}

static bool stroke_store(BsStrokeStore *s, const void *points, uint64_t np, const BsStrokeRun *runs, uint64_t nr) {
    s->point_count = s->run_count = 0;
    if (np > BS_STROKE_POINTS || nr > BS_STROKE_RUNS || (np && !points) || (nr && !runs)) return false;
    for (uint64_t i = 0; i < nr; ++i) {
        const BsStrokeRun *r = &runs[i];
        if (r->first > np || r->count > np - r->first || r->style >= BS_STROKE_STYLES ||
            !(r->x1 > r->x0) || !(r->y1 > r->y0)) return false;
    }
    if (!stroke_reserve(s, np, nr)) return false;
    if (np) memcpy(s->points, points, (size_t)np * sizeof(*s->points));
    if (nr) memcpy(s->runs, runs, (size_t)nr * sizeof(*s->runs));
    s->point_count = np;
    s->run_count = nr;
    return true;
}

bool bs_stroke_draw(id<MTLRenderCommandEncoder> enc, id<MTLDevice> device, uint32_t run, const TriInst *marker,
                    float z_ndc, char *err, size_t cap) {
    const BsStrokeStore *s = &g_strokes[bs_cv_selected];
    if (run >= s->run_count) {
        bs_err_set(err, cap, "stroke marker without queued stroke points");
        return false;
    }
    const BsStrokeRun *r = &s->runs[run];
    if (r->count < 2u) return true;
    const float w = r->x1 - r->x0, h = r->y1 - r->y0;
    const float ox = marker->a[0], oy = marker->a[1];
    const float xx = (marker->b[0] - ox) / w, xy = (marker->b[1] - oy) / w;
    const float yx = (marker->c[0] - ox) / h, yy = (marker->c[1] - oy) / h;
    const float zoom = sqrtf(fabsf(xx * yy - xy * yx));
    for (uint32_t i = 0; i < r->count; ++i) {
        StrokePoint p = s->points[r->first + i];
        const float dx = p.pos[0] - r->x0, dy = p.pos[1] - r->y0;
        p.pos[0] = ox + xx * dx + yx * dy;
        p.pos[1] = oy + xy * dx + yy * dy;
        p.radius = (_Float16)((float)p.radius * zoom);
        s->scratch[i] = p;
    }
    const StrokeQuadUniforms su = {
        .point_count = r->count,
        .style_mode = r->style,
        .miter_limit = 4.0f,
        .aa_margin = 1.5f,
        .z_ndc = z_ndc,
        .grain_seed = (float)(r->boil_step % 64u),
        .boil_amp = r->boil_amp * zoom,
        .boil_step = r->boil_step,
    };
    const size_t len = (size_t)r->count * sizeof(StrokePoint);
    if (len > BS_SH_INLINE_BYTES) {
        id<MTLBuffer> buf = [device newBufferWithBytes:s->scratch length:len options:MTLResourceStorageModeShared];
        if (!buf) {
            bs_err_set(err, cap, "allocating instanced stroke point buffer");
            return false;
        }
        [enc setVertexBuffer:buf offset:0 atIndex:0];
    } else {
        [enc setVertexBytes:s->scratch length:len atIndex:0];
    }
    [enc setVertexBytes:&su length:sizeof(su) atIndex:2];
    [enc setFragmentBytes:&su length:sizeof(su) atIndex:2];
    [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:(NSUInteger)(r->count - 1u)];
    return true;
}

#pragma GCC visibility pop

BLOODSHOT_EXPORT uint64_t bloodshot_canvas_strokes(const void *points, uint64_t np, const void *runs, uint64_t nr) {
    pthread_mutex_lock(&bs_cv_mu);
    const bool ok = stroke_store(&g_strokes[bs_cv_selected], points, np, runs, nr);
    if (!ok) bs_cv_fail("invalid queued stroke slice");
    pthread_mutex_unlock(&bs_cv_mu);
    return ok ? 1uLL : 0uLL;
}
