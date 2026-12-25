#import "ggml-metal-context.h"

#import "ggml-impl.h"
#import "ggml-backend-impl.h"

#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"
#import "ggml-metal-ops.h"

#import <Foundation/Foundation.h>

#import <Metal/Metal.h>

#include "bridge.h"

#undef MIN
#undef MAX
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#include <stdatomic.h>
static _Atomic long long g_gpuprobe_ns = 0;
static _Atomic long long g_gpuprobe_n = 0;
static _Atomic long long g_gpuprobe_ops = 0;
static _Atomic long long g_gpuprobe_ph_ns[4] = {0,0,0,0};
static _Atomic long long g_gpuprobe_ph_n[4] = {0,0,0,0};
static _Atomic int g_gpuprobe_ph = 0;
static _Atomic long long g_cpuprobe_poll_us = 0;
static _Atomic long long g_cpuprobe_enc_us = 0;
static _Atomic long long g_cpuprobe_loop_us = 0;
static _Atomic long long g_cpuprobe_n = 0;
extern _Atomic long long ggml_metal_dispatch_count;
static void gpuprobe_cb(id<MTLCommandBuffer> cb) {
    if (!getenv("MOESHIFT_GPU_PROBE")) return;
    const int ph = atomic_load(&g_gpuprobe_ph);
    [cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
        if (b.status == MTLCommandBufferStatusCompleted && b.GPUEndTime > b.GPUStartTime) {
            const long long ns = (long long)((b.GPUEndTime - b.GPUStartTime) * 1e9);
            atomic_fetch_add(&g_gpuprobe_ns, ns);
            atomic_fetch_add(&g_gpuprobe_n, 1);
            if (ph >= 0 && ph < 4) { atomic_fetch_add(&g_gpuprobe_ph_ns[ph], ns); atomic_fetch_add(&g_gpuprobe_ph_n[ph], 1); }
            if (getenv("MOESHIFT_GPU_PROBE")[0] == 108) fprintf(stderr, "[gpu_buf] %.3f\n", (b.GPUEndTime - b.GPUStartTime) * 1000.0);
        }
    }];
}
#define MAX(a, b) ((a) > (b) ? (a) : (b))

// max number of MTLCommandBuffer used to submit a graph for processing
#define GGML_METAL_MAX_COMMAND_BUFFERS 8

struct ggml_metal_command_buffer {
    id<MTLCommandBuffer> obj;
};

struct ggml_metal {
    char name[128];

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;

    ggml_metal_event_t ev_cpy; // for async copies

    dispatch_queue_t d_queue;

    // additional, inference-time compiled pipelines
    ggml_metal_pipelines_t pipelines_ext;

    bool use_fusion;
    bool use_concurrency;
    bool use_graph_optimize;

    int debug_graph;
    int debug_fusion;

    // how many times a given op was fused
    uint64_t fuse_cnt[GGML_OP_COUNT];

    // capture state
    int capture_compute;
    bool capture_started;

    id<MTLCaptureScope> capture_scope;

    id<MTLBuffer> router;
    id<MTLSharedEvent> mapped;
    uint64_t router_value;
    int decode_rows;

    id<MTLSharedEvent> shexp_ev;
    id<MTLSharedEvent> cq_sig;
    id<MTLSharedEvent> cq_done;
    uint64_t shexp_wait;
    id<MTLSharedEvent> shexp_x_ev;

    // command buffer state
    int n_cb;           // number of extra threads used to submit the command buffers
    int n_nodes_0;      // number of nodes submitted by the main thread
    int n_nodes_1;      // remaining number of nodes submitted by the n_cb threads
    int n_nodes_per_cb;

    struct ggml_cgraph * gf;

    // the callback given to the thread pool
    void (^encode_async)(size_t ith);

    // n_cb command buffers + 1 used by the main thread
    struct ggml_metal_command_buffer cmd_bufs[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    // extra command buffers for things like getting, setting and copying tensors
    NSMutableArray * cmd_bufs_ext;

    // the last command buffer queued into the Metal queue with operations relevant to the current Metal backend
    id<MTLCommandBuffer> cmd_buf_last;

    // abort ggml_metal_graph_compute if callback returns true
    ggml_abort_callback abort_callback;
    void *              abort_callback_data;

    // error state - set when a command buffer fails during synchronize
    // once set, graph_compute will return GGML_STATUS_FAILED until the backend is recreated
    bool has_error;
};

ggml_metal_t ggml_metal_init(ggml_metal_device_t dev) {
    GGML_LOG_INFO("%s: allocating\n", __func__);

#if TARGET_OS_OSX && !GGML_METAL_NDEBUG
    // Show all the Metal device instances in the system
    NSArray * devices = MTLCopyAllDevices();
    for (id<MTLDevice> device in devices) {
        GGML_LOG_INFO("%s: found device: %s\n", __func__, [[device name] UTF8String]);
    }
    [devices release]; // since it was created by a *Copy* C method
#endif

    // init context
    ggml_metal_t res = calloc(1, sizeof(struct ggml_metal));

    id<MTLDevice> device = ggml_metal_device_get_obj(dev);

    GGML_LOG_INFO("%s: picking default device: %s\n", __func__, [[device name] UTF8String]);

    // TODO: would it be better to have one queue for the backend and one queue for the device?
    //       the graph encoders and async ops would use the backend queue while the sync ops would use the device queue?
    //res->queue = [device newCommandQueue]; [TAG_QUEUE_PER_BACKEND]
    id<MTLCommandQueue> queue = ggml_metal_device_get_queue(dev);
    if (queue == nil) {
        GGML_LOG_ERROR("%s: error: failed to create command queue\n", __func__);
        return NULL;
    }

    res->dev = dev;
    res->lib = ggml_metal_device_get_library(dev);
    if (res->lib == NULL) {
        GGML_LOG_WARN("%s: the device does not have a precompiled Metal library - this is unexpected\n", __func__);
        GGML_LOG_WARN("%s: will try to compile it on the fly\n", __func__);

        res->lib = ggml_metal_library_init(dev);
        if (res->lib == NULL) {
            GGML_LOG_ERROR("%s: error: failed to initialize the Metal library\n", __func__);

            free(res);

            return NULL;
        }
    }

    res->ev_cpy = ggml_metal_device_event_init(dev);

    const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

    snprintf(res->name, sizeof(res->name), "%s", props_dev->name);

    res->d_queue = dispatch_queue_create("ggml-metal", DISPATCH_QUEUE_CONCURRENT);

    res->use_fusion      = getenv("GGML_METAL_FUSION_DISABLE") == nil;
    res->use_concurrency = getenv("GGML_METAL_CONCURRENCY_DISABLE") == nil;

    {
        const char * val = getenv("GGML_METAL_GRAPH_DEBUG");
        res->debug_graph = val ? atoi(val) : 0;
    }

    {
        const char * val = getenv("GGML_METAL_FUSION_DEBUG");
        res->debug_fusion = val ? atoi(val) : 0;
    }

    res->use_graph_optimize = true;

    if (getenv("GGML_METAL_GRAPH_OPTIMIZE_DISABLE") != NULL) {
        res->use_graph_optimize = false;
    }

    memset(res->fuse_cnt, 0, sizeof(res->fuse_cnt));

    GGML_LOG_INFO("%s: use fusion         = %s\n", __func__, res->use_fusion         ? "true" : "false");
    GGML_LOG_INFO("%s: use concurrency    = %s\n", __func__, res->use_concurrency    ? "true" : "false");
    GGML_LOG_INFO("%s: use graph optimize = %s\n", __func__, res->use_graph_optimize ? "true" : "false");

    res->capture_compute = 0;
    res->capture_started = false;
    res->capture_scope = nil;

    {
        const char * val = getenv("GGML_METAL_CAPTURE_COMPUTE");
        if (val) {
            res->capture_compute = atoi(val);
        }
    }

    res->has_error = false;

    res->gf = nil;
    res->encode_async = nil;
    for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        res->cmd_bufs[i].obj = nil;
    }

    res->cmd_bufs_ext = [[NSMutableArray alloc] init];

    res->cmd_buf_last = nil;

    res->pipelines_ext = ggml_metal_pipelines_init();

    return res;
}

void ggml_metal_free(ggml_metal_t ctx) {
    GGML_LOG_INFO("%s: deallocating\n", __func__);

    for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        if (ctx->cmd_bufs[i].obj) {
            [ctx->cmd_bufs[i].obj release];
        }
    }

    for (int i = 0; i < (int) ctx->cmd_bufs_ext.count; ++i) {
        if (ctx->cmd_bufs_ext[i]) {
            [ctx->cmd_bufs_ext[i] release];
        }
    }

    [ctx->cmd_bufs_ext removeAllObjects];
    [ctx->cmd_bufs_ext release];
    [ctx->router release];
    [ctx->mapped release];

    if (ctx->pipelines_ext) {
        ggml_metal_pipelines_free(ctx->pipelines_ext);
        ctx->pipelines_ext = nil;
    }

    if (ctx->debug_fusion > 0) {
        GGML_LOG_DEBUG("%s: fusion stats:\n", __func__);
        for (int i = 0; i < GGML_OP_COUNT; i++) {
            if (ctx->fuse_cnt[i] == 0) {
                continue;
            }

            // note: cannot use ggml_log here
            GGML_LOG_DEBUG("%s: - %s: %" PRIu64 "\n", __func__, ggml_op_name((enum ggml_op) i), ctx->fuse_cnt[i]);
        }
    }

    Block_release(ctx->encode_async);

    //[ctx->queue release]; // [TAG_QUEUE_PER_BACKEND]

    dispatch_release(ctx->d_queue);

    ggml_metal_device_event_free(ctx->dev, ctx->ev_cpy);

    free(ctx);
}

const char * ggml_metal_get_name(ggml_metal_t ctx) {
    return ctx->name;
}

void ggml_metal_synchronize(ggml_metal_t ctx) {
    // wait for any backend operations to finish
    if (ctx->cmd_buf_last) {
        [ctx->cmd_buf_last waitUntilCompleted];
        ctx->cmd_buf_last = nil;
    }

    // check status of all command buffers
    {
        const int n_cb = ctx->n_cb;

        for (int cb_idx = 0; cb_idx <= n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;
            if (!cmd_buf) {
                continue;
            }

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, cb_idx, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }
                ctx->has_error = true;
                return;
            }
        }
    }

    // release any completed extra command buffers
    if (ctx->cmd_bufs_ext.count > 0) {
        for (size_t i = 0; i < ctx->cmd_bufs_ext.count; ++i) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs_ext[i];

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, (int) i, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }

                // release this and all remaining command buffers before returning
                for (size_t j = i; j < ctx->cmd_bufs_ext.count; ++j) {
                    [ctx->cmd_bufs_ext[j] release];
                }
                [ctx->cmd_bufs_ext removeAllObjects];

                ctx->has_error = true;
                return;
            }

            [cmd_buf release];
        }

        [ctx->cmd_bufs_ext removeAllObjects];
    }
}

static struct ggml_metal_buffer_id ggml_metal_get_buffer_id(const struct ggml_tensor * t) {
    if (!t) {
        return (struct ggml_metal_buffer_id) { nil, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    return ggml_metal_buffer_get_id(buffer->context, t);
}

void ggml_metal_set_tensor_async(ggml_metal_t ctx, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    @autoreleasepool {
        // wrap the source data into a Metal buffer
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_src = [device newBufferWithBytes:data
                                                    length:size
                                                   options:MTLResourceStorageModeShared];

        GGML_ASSERT(buf_src);

        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(tensor);
        if (bid_dst.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_dst.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:buf_src
                   sourceOffset:0
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];
        [buf_src release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_get_tensor_async(ggml_metal_t ctx, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    @autoreleasepool {
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_dst = [device newBufferWithBytesNoCopy:data
                                                          length:size
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];

        GGML_ASSERT(buf_dst);

        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(tensor);
        if (bid_src.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_src.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:buf_dst
              destinationOffset:0
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];
        [buf_dst release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

bool ggml_metal_cpy_tensor_async(ggml_metal_t ctx_src, ggml_metal_t ctx_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    @autoreleasepool {
        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(src);
        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(dst);

        if (bid_src.metal == nil || bid_dst.metal == nil) {
            return false;
        }

        // queue the copy operation into the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx_src->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:ggml_nbytes(src)];

        [encoder endEncoding];

        ggml_metal_event_t ev_cpy = ggml_metal_get_ev_cpy(ctx_src);
        ggml_metal_event_encode_signal(ev_cpy, cmd_buf);

        [cmd_buf commit];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx_src->cmd_bufs_ext addObject:cmd_buf];
        ctx_src->cmd_buf_last = cmd_buf;

        [cmd_buf retain];

        ggml_metal_event_wait(ctx_dst, ev_cpy);

        return true;
    }
}

// Keep published IDs, CPU-mapped slots and GPU-resolved hits in three
// separate regions, away from graph scratch still in use by Metal.
enum { QWEN4_ROUTER_WORDS = 64, QWEN4_ROUTER_BYTES = QWEN4_ROUTER_WORDS * sizeof(uint32_t) };

static bool is_decode_map(const struct ggml_tensor * t) {
    return (t->op == GGML_OP_MAP_CUSTOM1 || t->op == GGML_OP_MAP_CUSTOM2) &&
           t->op_params[GGML_MOE_SLOT_MARKER_PARAM] == GGML_MOE_SLOT_MARKER &&
           t->op_params[GGML_MOE_PIPELINE_PARAM] == GGML_MOE_PIPELINE;
}

static int next_decode_map(struct ggml_cgraph * gf, int from) {
    for (int i = from; i < gf->n_nodes; ++i) {
        if (is_decode_map(gf->nodes[i])) return i;
    }
    return gf->n_nodes;
}

static int next_missing(struct ggml_cgraph * gf, int from, int end) {
    for (int i = from; i < end; ++i) {
        struct ggml_tensor * t = gf->nodes[i];
        if (t->op == GGML_OP_MUL_MAT_ID && t->op_params[GGML_MOE_PHASE_PARAM] == GGML_MOE_PHASE_MISSING) return i;
    }
    return end;
}

static int g_tclass_op[4096];
static void encode_ops_raw(ggml_metal_t ctx, struct ggml_cgraph * gf, int first, int end,
                       id<MTLCommandBuffer> cmd, size_t offset) {
    ggml_metal_op_t ops = ggml_metal_op_init(ctx->dev, cmd, gf, first, end, ctx->use_fusion,
            ctx->use_concurrency, ctx->capture_started, ctx->debug_graph, ctx->debug_fusion);
    ggml_metal_op_qwen4(ops, (struct ggml_metal_buffer_id) { ctx->router, offset }, ctx->decode_rows);
    for (int i = 0; i < ggml_metal_op_n_nodes(ops);) {
        if (getenv("MOESHIFT_GPU_TCLASS") != NULL) {
            const int si = ggml_metal_op_sample(ops);
            if (si >= 0 && si < 4096) g_tclass_op[si] = (int) gf->nodes[first + i]->op;
        }
        const int n = ggml_metal_op_encode(ops, i);
        GGML_ASSERT(n > 0);
        i += n;
        atomic_fetch_add(&g_gpuprobe_ops, 1);
    }
    ggml_metal_op_free(ops);
}

static void cq_post(struct ggml_tensor * node, uint64_t v, id<MTLSharedEvent> sig, id<MTLSharedEvent> done);
static void cpu_split_run(struct ggml_tensor * out);

static void encode_ops(ggml_metal_t ctx, struct ggml_cgraph * gf, int first, int end,
                       id<MTLCommandBuffer> cmd, size_t offset) {
    if (ctx->cq_sig && ctx->cq_done && end > first) {
        int sig_i = -1, cat_i = -1;
        for (int i = first; i < end; ++i) {
            const char * nm = gf->nodes[i]->name;
            if (sig_i < 0 && strncmp(nm, "cpusig", 6) == 0) sig_i = i;
            if (sig_i >= 0 && cat_i < 0 && strncmp(nm, "cpucat", 6) == 0) cat_i = i;
        }
        if (sig_i >= 0 && cat_i > sig_i) {
            struct ggml_tensor * cq = NULL;
            for (int i = first; i < cat_i; ++i) {
                if (strncmp(gf->nodes[i]->name, "cpuq", 4) == 0) { cq = gf->nodes[i]; break; }
            }
            static uint64_t cq_seq = 0;
            const uint64_t v = ++cq_seq;
            if (cq) cq_post(cq, v, ctx->cq_sig, ctx->cq_done);
            encode_ops_raw(ctx, gf, first, sig_i, cmd, offset);
            [cmd encodeSignalEvent:ctx->cq_sig value:v];
            encode_ops_raw(ctx, gf, sig_i, cat_i, cmd, offset);
            [cmd encodeWaitForEvent:ctx->cq_done value:v];
            encode_ops_raw(ctx, gf, cat_i, end, cmd, offset);
            return;
        }
    }
    encode_ops_raw(ctx, gf, first, end, cmd, offset);
}

static int g_cbsplit_n = 0;

static void cbsplit_cb(id<MTLCommandBuffer> cb, int a, int b) {
    [cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
        if (c.status == MTLCommandBufferStatusCompleted && g_cbsplit_n < 900) {
            g_cbsplit_n++;
            const double dt = (c.GPUEndTime - c.GPUStartTime) * 1e3;
            fprintf(stderr, "[cbsplit] %d..%d %.3f ms\n", a, b, dt);
        }
    }];
}

static id<MTLCommandBuffer> encode_range(ggml_metal_t ctx, struct ggml_cgraph * gf, int first, int end, bool ahead) {
    id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
    id<MTLCommandBuffer> cmd = [queue commandBufferWithUnretainedReferences];
    if (first > 0 && is_decode_map(gf->nodes[first-1])) {
        [cmd encodeWaitForEvent:ctx->mapped value:ctx->router_value];
    }
    const int missing = next_missing(gf, first, end);
    if (missing < end) {
        uint64_t value = 0;
        void * ticket = les_io_lookup(gf->nodes[missing]->src[0]->data, &value);
        if (ticket) les_io_encode_wait(ticket, value + ahead, cmd);
    }
    {
        const char * cbs = getenv("MOESHIFT_CBSPLIT");
        if (cbs != NULL) {
            const int nsplit = atoi(cbs);
            if (nsplit > 1 && end - first > 1) {
                const int per = (end - first + nsplit - 1) / nsplit;
                id<MTLCommandBuffer> last = nil;
                for (int a = first; a < end; a += per) {
                    const int b = (a + per < end) ? (a + per) : end;
                    id<MTLCommandBuffer> pc = [queue commandBufferWithUnretainedReferences];
                    if (a == first) {
                        if (first > 0 && is_decode_map(gf->nodes[first-1])) {
                            [pc encodeWaitForEvent:ctx->mapped value:ctx->router_value];
                        }
                        if (missing < end) {
                            uint64_t value = 0;
                            void * ticket = les_io_lookup(gf->nodes[missing]->src[0]->data, &value);
                            if (ticket) les_io_encode_wait(ticket, value + ahead, pc);
                        }
                    }
                    encode_ops(ctx, gf, a, b, pc, QWEN4_ROUTER_BYTES);
                    cbsplit_cb(pc, a, b);
                    if (b < end) [pc commit];
                    last = pc;
                }
                return last;
            }
        }
    }
    if (ctx->shexp_wait && ctx->shexp_ev) {
        int wa = end;
        for (int i = first; i < end; ++i) {
            if (strncmp(gf->nodes[i]->name, "ffn_out-", 8) == 0) { wa = i; break; }
        }
        if (wa > first) encode_ops(ctx, gf, first, wa, cmd, QWEN4_ROUTER_BYTES);
        [cmd encodeWaitForEvent:ctx->shexp_ev value:ctx->shexp_wait];
        static int wprinted = 0;
        if (wprinted < 14) { wprinted++; fprintf(stderr, "[shexp-wait] at=%d range=%d..%d val=%llu\n", wa, first, end, (unsigned long long) ctx->shexp_wait); }
        ctx->shexp_wait = 0;
        if (wa < end) encode_ops(ctx, gf, wa, end, cmd, QWEN4_ROUTER_BYTES);
    } else {
        encode_ops(ctx, gf, first, end, cmd, QWEN4_ROUTER_BYTES);
    }
    return cmd;
}

#include <dispatch/dispatch.h>
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

// CPU shared-expert decode assist (ggml-cpu graph per layer)
struct moe_shexp_layer {
    const struct ggml_tensor * x;
    const struct ggml_tensor * wg;
    const struct ggml_tensor * wu;
    const struct ggml_tensor * wd;
    const struct ggml_tensor * wgi;
    struct ggml_tensor * out;
};

static struct moe_shexp_layer moe_shexp[64];
static int moe_shexp_layers = -1;
static uint64_t moe_shexp_seq = 0;
static ggml_backend_t moe_cpu_be = NULL;
static struct ggml_context * moe_cpu_ctx[64];
static struct ggml_cgraph  * moe_cpu_gf[64];
static ggml_gallocr_t moe_cpu_alloc[64];
static struct ggml_tensor  * moe_cpu_x[64];
static struct ggml_tensor  * moe_cpu_out[64];

static int moe_shexp_layer_of(const char * nm) {
    const char * dash = strrchr(nm, 45);
    return dash ? atoi(dash + 1) : -1;
}

// ---- CPU expert-slice assist (MOESHIFT_CPU_EXP=N): last N of the 8 routed experts computed on the CPU ----
struct cpu_exp_layer {
    struct ggml_tensor * gate_exps;
    struct ggml_tensor * up_exps;
    struct ggml_tensor * down_exps;
    struct ggml_tensor * cur;
    struct ggml_tensor * down;
};
static struct cpu_exp_layer cpu_exp[64];
static int cpu_exp_layers = 0;
static struct ggml_context * cpu_exp_ctx[64];
static struct ggml_cgraph   * cpu_exp_gf[64];
static ggml_gallocr_t         cpu_exp_al[64];
static struct ggml_tensor   * cpu_exp_x[64];
static struct ggml_tensor   * cpu_exp_ids[64];
static struct ggml_tensor   * cpu_exp_out[64];
static ggml_backend_t         cpu_exp_be = NULL;

static void cpu_exp_collect(struct ggml_cgraph * gf) {
    memset(cpu_exp, 0, sizeof(cpu_exp));
    cpu_exp_layers = 0;
    for (int i = 0; i < gf->n_nodes; ++i) {
        struct ggml_tensor * t = gf->nodes[i];
        const char * nm = t->name;
        const int il = moe_shexp_layer_of(nm);
        if (il < 0 || il >= 64) continue;
        if (strncmp(nm, "ffn_moe_ready_gate-", 19) == 0) {
            cpu_exp[il].gate_exps = t->src[0];
            cpu_exp[il].cur = t->src[1];
        } else if (strncmp(nm, "ffn_moe_ready_up-", 17) == 0) {
            cpu_exp[il].up_exps = t->src[0];
        } else if (strncmp(nm, "ffn_moe_ready_down-", 19) == 0) {
            cpu_exp[il].down_exps = t->src[0];
            cpu_exp[il].down = t;
        }
    }
    for (int il = 0; il < 64; ++il) {
        if (cpu_exp[il].gate_exps) cpu_exp_layers = il + 1;
    }
}

static int cpu_exp_build(int il, int n_cpu) {
    if (cpu_exp_gf[il]) return 0;
    struct cpu_exp_layer * L = &cpu_exp[il];
    if (!L->gate_exps || !L->up_exps || !L->down_exps || !L->cur) return -1;
    if (L->gate_exps->ne[2] <= n_cpu) return -1;
    if (!cpu_exp_be) {
        cpu_exp_be = ggml_backend_cpu_init();
        if (!cpu_exp_be) return -1;
        const char * nts = getenv("MOESHIFT_CPU_EXP_THREADS");
        ggml_backend_cpu_set_n_threads(cpu_exp_be, nts ? atoi(nts) : 4);
    }
    struct ggml_init_params ip = { 4 * 1024 * 1024, NULL, true };
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) return -1;
    const int64_t ne0 = L->gate_exps->ne[0];
    const int64_t ne1 = L->gate_exps->ne[1];
    const int64_t ne2 = L->gate_exps->ne[2];
    if (ne0 != 2048 || ne1 != L->up_exps->ne[1] || L->down_exps->ne[0] != ne1 || L->down_exps->ne[1] != ne0) {
        ggml_free(ctx); return -2;
    }
    struct ggml_tensor * wg = ggml_new_tensor_3d(ctx, L->gate_exps->type, ne0, ne1, ne2); wg->data = L->gate_exps->data;
    struct ggml_tensor * wu = ggml_new_tensor_3d(ctx, L->up_exps->type,   ne0, ne1, ne2); wu->data = L->up_exps->data;
    struct ggml_tensor * wd = ggml_new_tensor_3d(ctx, L->down_exps->type, ne1, ne0, ne2); wd->data = L->down_exps->data;
    struct ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, 1);
    struct ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_cpu);
    ggml_set_input(x);
    ggml_set_input(ids);
    struct ggml_tensor * g = ggml_mul_mat_id(ctx, wg, x, ids);
    struct ggml_tensor * u = ggml_mul_mat_id(ctx, wu, x, ids);
    struct ggml_tensor * h = ggml_swiglu_split(ctx, g, u);
    struct ggml_tensor * d = ggml_mul_mat_id(ctx, wd, h, ids);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, d);
    ggml_gallocr_t al = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu_exp_be));
    if (!al || !ggml_gallocr_alloc_graph(al, gf)) { ggml_free(ctx); return -3; }
    cpu_exp_ctx[il] = ctx;
    cpu_exp_gf[il]  = gf;
    cpu_exp_al[il]  = al;
    cpu_exp_x[il]   = x;
    cpu_exp_ids[il] = ids;
    cpu_exp_out[il] = d;
    if (getenv("MOESHIFT_CPU_EXP_DBG") != NULL) {
        fprintf(stderr, "[cexp-build] il=%d gate=%s [%lld,%lld,%lld] x=%s[%lld,%lld] ids.n=%lld out.ne=(%lld,%lld,%lld,%lld)\n",
            il, ggml_type_name(L->gate_exps->type), (long long)ne0, (long long)ne1, (long long)ne2,
            ggml_type_name(L->cur->type), (long long)L->cur->ne[0], (long long)L->cur->ne[1],
            (long long)ids->ne[0], (long long)d->ne[0], (long long)d->ne[1], (long long)d->ne[2], (long long)d->ne[3]);
    }
    return 0;
}

static int cpu_exp_run(int il, const int32_t * sel, int n_cpu) {
    if (il < 0 || il >= 64) return 0;
    if (!cpu_exp_gf[il] && cpu_exp_build(il, n_cpu) != 0) return 0;
    struct cpu_exp_layer * L = &cpu_exp[il];
    if (!L->cur || !L->down || !L->cur->data) return 0;
    const int64_t ne0 = cpu_exp_x[il]->ne[0];
    if (getenv("MOESHIFT_CPU_EXP_DBG") != NULL) {
        static int dbg_n = 0;
        if (dbg_n < 6) { dbg_n++;
            fprintf(stderr, "[cexp-run] il=%d n_cpu=%d sel=%d,%d curdata=%p out.data=%p\n",
                il, n_cpu, sel[0], sel[1], (void*) L->cur->data, (void*) L->down->data);
        }
    }
    memcpy(cpu_exp_x[il]->data, L->cur->data, ne0 * sizeof(float));
    memcpy(cpu_exp_ids[il]->data, sel, n_cpu * sizeof(int32_t));
    if (ggml_backend_graph_compute(cpu_exp_be, cpu_exp_gf[il]) != GGML_STATUS_SUCCESS) return 0;
    const int n_slots = (int) L->down->ne[1];
    if (n_cpu > n_slots) return 0;
    const int slot0 = n_slots - n_cpu;
    const size_t row = ne0 * sizeof(float);
    for (int k = 0; k < n_cpu; ++k) {
        char * dst = (char *) L->down->data + (size_t)(slot0 + k) * L->down->nb[1];
        const char * src = (const char *) cpu_exp_out[il]->data + (size_t) k * cpu_exp_out[il]->nb[1];
        memcpy(dst, src, row);
    }
    return 1;
}

static void moe_shexp_collect(struct ggml_cgraph * gf) {
    memset(moe_shexp, 0, sizeof(moe_shexp));
    moe_shexp_layers = 0;
    for (int i = 0; i < gf->n_nodes; ++i) {
        struct ggml_tensor * t = gf->nodes[i];
        if (t->ne[1] != 1) continue;
        const char * nm = t->name;
        const int il = moe_shexp_layer_of(nm);
        if (il < 0 || il >= 64) continue;
        struct moe_shexp_layer * L = &moe_shexp[il];
        if (strncmp(nm, "ffn_gate-", 9) == 0) { L->wg = t->src[0]; L->x = t->src[1]; }
        else if (strncmp(nm, "ffn_up-", 7) == 0) { L->wu = t->src[0]; }
        else if (strncmp(nm, "ffn_shexp-", 10) == 0) { L->wd = t->src[0]; }
        else if (strncmp(nm, "shared_expert_gate-", 19) == 0) { L->wgi = t->src[0]; }
        else if (strncmp(nm, "ffn_shexp_gated-", 16) == 0) { L->out = t; }
        if (il + 1 > moe_shexp_layers) moe_shexp_layers = il + 1;
    }
    static int typed = 0;
    if (!typed && moe_shexp_layers > 0) {
        typed = 1;
        for (int j = 0; j < moe_shexp_layers; ++j) {
            fprintf(stderr, "[shexp-type] il=%d wg=%d wu=%d wd=%d wgi=%d nff=%lld\n", j,
                moe_shexp[j].wg ? (int) moe_shexp[j].wg->type : -1,
                moe_shexp[j].wu ? (int) moe_shexp[j].wu->type : -1,
                moe_shexp[j].wd ? (int) moe_shexp[j].wd->type : -1,
                moe_shexp[j].wgi ? (int) moe_shexp[j].wgi->type : -1,
                moe_shexp[j].wg ? (long long) moe_shexp[j].wg->ne[1] : -1);
        }
    }
}

static int moe_cpu_build(int il) {
    if (moe_cpu_gf[il]) return 0;
    const struct moe_shexp_layer * L = &moe_shexp[il];
    if (!L->wg || !L->wu || !L->wd || !L->wgi) return -1;
    if (!moe_cpu_be) {
        moe_cpu_be = ggml_backend_cpu_init();
        if (!moe_cpu_be) return -1;
        const char * nts = getenv("MOESHIFT_CPU_SHEXP_THREADS");
        const int nt = nts ? atoi(nts) : 2;
        ggml_backend_cpu_set_n_threads(moe_cpu_be, nt);
        struct ggml_threadpool_params tpp = ggml_threadpool_params_default(nt);
        ggml_threadpool_t tp = ggml_threadpool_new(&tpp);
        if (tp) ggml_backend_cpu_set_threadpool(moe_cpu_be, tp);
    }
    struct ggml_init_params ip = { 4 * 1024 * 1024, NULL, true };
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) return -1;
    const int n_embd = (int) L->wg->ne[0];
    const int n_ff = (int) L->wg->ne[1];
    if (n_embd != 2048 || n_ff <= 0 || L->wu->ne[1] != n_ff || L->wd->ne[0] != n_ff || L->wd->ne[1] != n_embd) return -2;
    struct ggml_tensor * wg = ggml_new_tensor_2d(ctx, L->wg->type, n_embd, n_ff); wg->data = L->wg->data;
    struct ggml_tensor * wu = ggml_new_tensor_2d(ctx, L->wu->type, n_embd, n_ff); wu->data = L->wu->data;
    struct ggml_tensor * wd = ggml_new_tensor_2d(ctx, L->wd->type, n_ff, n_embd); wd->data = L->wd->data;
    struct ggml_tensor * wgi = ggml_new_tensor_2d(ctx, L->wgi->type, n_embd, 1); wgi->data = L->wgi->data;
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1);
    ggml_set_input(x);
    struct ggml_tensor * g = ggml_mul_mat(ctx, wg, x);
    struct ggml_tensor * u = ggml_mul_mat(ctx, wu, x);
    struct ggml_tensor * act = ggml_mul(ctx, ggml_silu(ctx, g), u);
    struct ggml_tensor * sg = ggml_sigmoid(ctx, ggml_mul_mat(ctx, wgi, x));
    struct ggml_tensor * out = ggml_mul(ctx, ggml_mul_mat(ctx, wd, act), sg);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t al = ggml_gallocr_new(ggml_backend_get_default_buffer_type(moe_cpu_be));
    if (!al) return -1;
    if (!ggml_gallocr_alloc_graph(al, gf)) return -1;
    moe_cpu_ctx[il] = ctx;
    moe_cpu_gf[il] = gf;
    moe_cpu_alloc[il] = al;
    moe_cpu_x[il] = x;
    moe_cpu_out[il] = out;
    return 0;
}

static int moe_shexp_run(int il, int nth) {
    (void) nth;
    static int dbg = 0;
    const int d = dbg++;
    if (il < 0 || il >= moe_shexp_layers || il >= 64) return 0;
    struct moe_shexp_layer * L = &moe_shexp[il];
    if (!L->x || !L->out) return 0;
    if (!moe_cpu_gf[il] && moe_cpu_build(il) != 0) {
        if (d < 3) fprintf(stderr, "[shexp] build fail il=%d x.t=%d wg.t=%d wu.t=%d wd.t=%d wgi.t=%d\n", il,
            L->x ? (int) L->x->type : -1, L->wg ? (int) L->wg->type : -1, L->wu ? (int) L->wu->type : -1,
            L->wd ? (int) L->wd->type : -1, L->wgi ? (int) L->wgi->type : -1);
        return 0;
    }
    const float * x = (const float *) L->x->data;
    if (!x) return 0;
    if (il == 0 && d < 4) fprintf(stderr, "[shexp] il0 xt=%d xne=(%lld,%lld) x0=%.4f %.4f %.4f\n",
        (int) L->x->type, (long long) L->x->ne[0], (long long) L->x->ne[1], x[0], x[1], x[2]);
    static int dumped[64];
    if (getenv("MOESHIFT_CPU_SHEXP_DUMP") != NULL && il < 64 && dumped[il] == 0) {
        dumped[il] = 1;
        char fn[256];
        snprintf(fn, sizeof(fn), "/Users/ildarfarkhshatov/pi-bench/dbg_x_%d.bin", il);
        FILE * f = fopen(fn, "wb"); if (f) { fwrite(x, 1, 2048 * 4, f); fclose(f); }
        snprintf(fn, sizeof(fn), "/Users/ildarfarkhshatov/pi-bench/dbg_wg_%d.bin", il);
        f = fopen(fn, "wb"); if (f) { fwrite(L->wg->data, 1, 512 * 64 * 34, f); fclose(f); }
        snprintf(fn, sizeof(fn), "/Users/ildarfarkhshatov/pi-bench/dbg_wu_%d.bin", il);
        f = fopen(fn, "wb"); if (f) { fwrite(L->wu->data, 1, 512 * 64 * 34, f); fclose(f); }
        snprintf(fn, sizeof(fn), "/Users/ildarfarkhshatov/pi-bench/dbg_wd_%d.bin", il);
        f = fopen(fn, "wb"); if (f) { fwrite(L->wd->data, 1, 2048 * 16 * 34, f); fclose(f); }
        snprintf(fn, sizeof(fn), "/Users/ildarfarkhshatov/pi-bench/dbg_wgi_%d.bin", il);
        f = fopen(fn, "wb"); if (f) { fwrite(L->wgi->data, 1, 2048 * 4, f); fclose(f); }
    }
    const int64_t t0 = ggml_time_us();
    memcpy(moe_cpu_x[il]->data, x, 2048 * sizeof(float));
    const enum ggml_status st = ggml_backend_graph_compute(moe_cpu_be, moe_cpu_gf[il]);
    if (st != GGML_STATUS_SUCCESS) return 0;
    const int64_t t1 = ggml_time_us();
    memcpy(L->out->data, moe_cpu_out[il]->data, 2048 * sizeof(float));
    {
        static long long tsum = 0;
        static int tcnt = 0;
        tsum += (t1 - t0);
        tcnt++;
        if ((tcnt % 4000) == 0) fprintf(stderr, "[shexp-time] n=%d avg_us=%.0f\n", tcnt, (double) tsum / tcnt);
    }
    if (getenv("MOESHIFT_CPU_SHEXP_DUMP") != NULL && il < 64 && dumped[il] == 1) {
        dumped[il] = 2;
        char fn[256];
        snprintf(fn, sizeof(fn), "/Users/ildarfarkhshatov/pi-bench/dbg_out_%d.bin", il);
        FILE * f = fopen(fn, "wb"); if (f) { fwrite(moe_cpu_out[il]->data, 1, 2048 * 4, f); fclose(f); }
    }
    if (il == 0 && d < 4) {
        const float * op = (const float *) moe_cpu_out[il]->data;
        fprintf(stderr, "[shexp] il0 out.t=%d out0=%.4f %.4f %.4f us=%lld\n", (int) L->out->type, op[0], op[1], op[2], (long long) (t1 - t0));
    }
    return 1;
}

#include <pthread.h>
static pthread_t moe_wt;
static pthread_mutex_t moe_wm = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t moe_wc = PTHREAD_COND_INITIALIZER;
static int moe_wjob_ready = 0;
static int moe_wjob_il = -1;
static uint64_t moe_wjob_val = 0;
static id<MTLSharedEvent> moe_wjob_ev = nil;
static int moe_wstop = 0;

static void * moe_worker_main(void * arg) {
    (void) arg;
    for (;;) {
        pthread_mutex_lock(&moe_wm);
        while (!moe_wjob_ready && !moe_wstop) pthread_cond_wait(&moe_wc, &moe_wm);
        if (moe_wstop) { pthread_mutex_unlock(&moe_wm); break; }
        moe_wjob_ready = 0;
        const int il = moe_wjob_il;
        const uint64_t v = moe_wjob_val;
        id<MTLSharedEvent> ev = moe_wjob_ev;
        pthread_mutex_unlock(&moe_wm);
        (void) moe_shexp_run(il, 2);
        ev.signaledValue = v;
    }
    return NULL;
}

static void moe_shexp_post(int il, uint64_t v, id<MTLSharedEvent> ev) {
    static int started = 0;
    if (!started) { started = 1; pthread_create(&moe_wt, NULL, moe_worker_main, NULL); }
    pthread_mutex_lock(&moe_wm);
    moe_wjob_il = il;
    moe_wjob_val = v;
    moe_wjob_ev = ev;
    moe_wjob_ready = 1;
    pthread_cond_signal(&moe_wc);
    pthread_mutex_unlock(&moe_wm);
}

// Prepare the shared and resident work while the previous router runs.
// Only the small ID mapping needs the router result on the CPU.
static int cpu_find_node(const struct ggml_cgraph * gf, const char * nm, size_t len) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (strncmp(gf->nodes[i]->name, nm, len) == 0) return i;
    }
    return -1;
}

static ggml_backend_t cpu_out_be = NULL;

struct cq_entry {
    const void * wdata;
    int64_t ne0, ne1;
    struct ggml_context * cc;
    struct ggml_cgraph * cg;
    ggml_gallocr_t al;
    struct ggml_tensor * x;
    struct ggml_tensor * r;
};
static struct cq_entry cq_cache[128];
static int cq_cache_n = 0;

static void cpu_split_run(struct ggml_tensor * out) {
    if (!out || !out->src[0] || !out->src[1]) return;
    struct ggml_tensor * wv  = out->src[0];
    struct ggml_tensor * xin = out->src[1];
    if (!wv->data || !xin->data || !out->data) return;
    if (!cpu_out_be) {
        cpu_out_be = ggml_backend_cpu_init();
        if (!cpu_out_be) return;
        const char * nts = getenv("MOESHIFT_CPU_OUT_THREADS");
        const int nt = nts ? atoi(nts) : 4;
        ggml_backend_cpu_set_n_threads(cpu_out_be, nt);
        struct ggml_threadpool_params tpp = ggml_threadpool_params_default(nt);
        ggml_threadpool_t tp = ggml_threadpool_new(&tpp);
        if (tp) ggml_backend_cpu_set_threadpool(cpu_out_be, tp);
    }
    struct cq_entry * e = NULL;
    for (int i = 0; i < cq_cache_n; ++i) {
        if (cq_cache[i].wdata == wv->data && cq_cache[i].ne0 == wv->ne[0] && cq_cache[i].ne1 == wv->ne[1]) {
            e = &cq_cache[i];
            break;
        }
    }
    if (!e) {
        if (cq_cache_n >= 128) return;
        struct ggml_init_params ip = { 2 * 1024 * 1024, NULL, true };
        struct ggml_context * cc = ggml_init(ip);
        if (!cc) return;
        struct ggml_tensor * w = ggml_new_tensor_2d(cc, wv->type, wv->ne[0], wv->ne[1]);
        w->data = wv->data;
        struct ggml_tensor * x = ggml_new_tensor_2d(cc, GGML_TYPE_F32, xin->ne[0], 1);
        ggml_set_input(x);
        struct ggml_tensor * r = ggml_mul_mat(cc, w, x);
        struct ggml_cgraph * cg = ggml_new_graph(cc);
        ggml_build_forward_expand(cg, r);
        ggml_gallocr_t al = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu_out_be));
        if (!al || !ggml_gallocr_alloc_graph(al, cg)) { ggml_free(cc); return; }
        e = &cq_cache[cq_cache_n++];
        e->wdata = wv->data; e->ne0 = wv->ne[0]; e->ne1 = wv->ne[1];
        e->cc = cc; e->cg = cg; e->al = al; e->x = x; e->r = r;
    }
    memcpy(e->x->data, xin->data, ggml_nbytes(e->x));
    const int64_t t_cpu0 = ggml_time_us();
    const enum ggml_status cst = ggml_backend_graph_compute(cpu_out_be, e->cg);
    const int64_t t_cpu1 = ggml_time_us();
    if (cst == GGML_STATUS_SUCCESS) {
        memcpy(out->data, e->r->data, ggml_nbytes(out));
    }
    if (getenv("MOESHIFT_CPU_OUT_DBG") != NULL) {
        fprintf(stderr, "[cpuout-time] %.3f ms rows=%lld st=%d\n", (double)(t_cpu1 - t_cpu0)/1000.0, (long long) out->ne[0], (int) cst);
    }
}

static void cpu_out_run(struct ggml_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (strncmp(gf->nodes[i]->name, "cpuout", 6) == 0) { cpu_split_run(gf->nodes[i]); return; }
    }
}

#include <pthread.h>
static pthread_t cq_wt;
static pthread_mutex_t cq_wm = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cq_wc = PTHREAD_COND_INITIALIZER;
static int cq_job_ready = 0;
static struct ggml_tensor * cq_job_node = NULL;
static uint64_t cq_job_val = 0;
static id<MTLSharedEvent> cq_job_sig = nil;
static id<MTLSharedEvent> cq_job_done = nil;
static int cq_wstop = 0;

static void * cq_worker_main(void * arg) {
    (void) arg;
    for (;;) {
        pthread_mutex_lock(&cq_wm);
        while (!cq_job_ready && !cq_wstop) pthread_cond_wait(&cq_wc, &cq_wm);
        if (cq_wstop) { pthread_mutex_unlock(&cq_wm); break; }
        cq_job_ready = 0;
        struct ggml_tensor * node = cq_job_node;
        const uint64_t v = cq_job_val;
        id<MTLSharedEvent> sig = cq_job_sig;
        id<MTLSharedEvent> done = cq_job_done;
        pthread_mutex_unlock(&cq_wm);
        while (sig.signaledValue < v) { }
        cpu_split_run(node);
        done.signaledValue = v;
    }
    return NULL;
}

static void cq_post(struct ggml_tensor * node, uint64_t v, id<MTLSharedEvent> sig, id<MTLSharedEvent> done) {
    static int started = 0;
    if (!started) { started = 1; pthread_create(&cq_wt, NULL, cq_worker_main, NULL); }
    pthread_mutex_lock(&cq_wm);
    cq_job_node = node;
    cq_job_val = v;
    cq_job_sig = sig;
    cq_job_done = done;
    cq_job_ready = 1;
    pthread_cond_signal(&cq_wc);
    pthread_mutex_unlock(&cq_wm);
}

static enum ggml_status decode_layers(ggml_metal_t ctx, struct ggml_cgraph * gf, int map) {
    @autoreleasepool {
        ctx->decode_rows = gf->nodes[map]->ne[1];
        const int cpuout_idx = getenv("MOESHIFT_CPU_OUT") != NULL ? cpu_find_node(gf, "cpuout", 6) : -1;
        const int h_idx = cpuout_idx >= 0 ? cpu_find_node(gf, "result_norm", 11) : -1;
        const int c_idx = cpuout_idx >= 0 ? cpu_find_node(gf, "result_output", 13) : -1;
        int precommitted = 0;
        if (getenv("MOESHIFT_CPU_SHEXP") != NULL) moe_shexp_collect(gf);
        if (getenv("MOESHIFT_CPU_EXP") != NULL) cpu_exp_collect(gf);
        if (getenv("MOESHIFT_DUMP_GRAPH")) {
            static int moe_dumped = 0;
            if (!moe_dumped) {
                moe_dumped = 1;
                for (int i = 0; i < gf->n_nodes; ++i) {
                    struct ggml_tensor * tn = gf->nodes[i];
                    fprintf(stderr, "[graph] %4d %-16s %-26s [%lld,%lld,%lld,%lld] %s",
                        i, ggml_op_name(tn->op), tn->name,
                        (long long) tn->ne[0], (long long) tn->ne[1], (long long) tn->ne[2], (long long) tn->ne[3],
                        (tn->flags & GGML_TENSOR_FLAG_COMPUTE) ? "C" : "-");
                    if ((tn->op == GGML_OP_MUL_MAT || tn->op == GGML_OP_MUL_MAT_ID) && tn->src[0] && tn->src[1]) {
                        fprintf(stderr, " a=%s %lldx%lld b=%s",
                            ggml_type_name(tn->src[0]->type), (long long) tn->src[0]->ne[0], (long long) tn->src[0]->ne[1],
                            ggml_type_name(tn->src[1]->type));
                    }
                    fprintf(stderr, "\n");
                }
            }
        }
        if (!ctx->router) {
            id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
            ctx->router = [device newBufferWithLength:3*QWEN4_ROUTER_BYTES options:MTLResourceStorageModeShared];
            if (ctx->router) ctx->mapped = [device newSharedEvent];
            if (ctx->router) ctx->shexp_ev = [device newSharedEvent];
            if (ctx->router) ctx->shexp_x_ev = [device newSharedEvent];
            if (ctx->router) ctx->cq_sig = [device newSharedEvent];
            if (ctx->router) ctx->cq_done = [device newSharedEvent];
        }
        if (!ctx->router || !ctx->mapped) {
            GGML_LOG_ERROR("%s: failed to allocate router synchronization resources\n", __func__);
            return GGML_STATUS_ALLOC_FAILED;
        }
        const char * name = "kernel_qwen4_publish";
        struct ggml_metal_pipeline_with_params pub = ggml_metal_library_get_pipeline(ctx->lib, name);
        if (!pub.pipeline) pub = ggml_metal_library_compile_pipeline(ctx->lib, name, name, NULL);
        if (!pub.pipeline) return GGML_STATUS_FAILED;
        atomic_store(&g_gpuprobe_ph, 0);
        id<MTLCommandBuffer> prev = encode_range(ctx, gf, 0, map, false);
        gpuprobe_cb(prev);
        while (map < gf->n_nodes) {
            const int64_t t_iter0 = ggml_time_us();
            struct ggml_tensor * t = gf->nodes[map];
            struct ggml_tensor * src = t->src[0];
            struct ggml_tensor * pred = t->op == GGML_OP_MAP_CUSTOM2 ? t->src[1] : NULL;
            uint32_t n = ggml_nelements(src);
            uint32_t count = n + (pred ? ggml_nelements(pred) : 0);
            GGML_ASSERT(count <= QWEN4_ROUTER_WORDS && ggml_nbytes(t) <= QWEN4_ROUTER_BYTES);
            const int end = next_decode_map(gf, map + 1);
            const int split = next_missing(gf, map + 1, end);
            const int32_t * table = NULL;
            if (t->op_params[8] == GGML_QWEN4_HITS && split < end) {
                memcpy(&table, t->op_params + 9, sizeof(table));
            }
            // One atomic word per ID. The generation and ID are observed together,
            // so the host never reads the router's temporary graph buffers.
            uint32_t args[2] = { n, (uint32_t)(++ctx->router_value << 8) };
            struct ggml_metal_buffer_id mailbox = {ctx->router, 0};
            ggml_metal_encoder_t enc = ggml_metal_encoder_init(prev, false);
            ggml_metal_encoder_set_pipeline(enc, pub);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(src), 0);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(pred ? pred : src), 1);
            ggml_metal_encoder_set_buffer(enc, mailbox, 2);
            ggml_metal_encoder_set_bytes(enc, args, sizeof(args), 3);
            int32_t none = -1;
            ggml_metal_encoder_set_bytes(enc, table ? table : &none, table ? 256*sizeof(int32_t) : sizeof(none), 4);
            uint32_t hits = table != NULL;
            ggml_metal_encoder_set_bytes(enc, &hits, sizeof(hits), 5);
            ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, count, 1, 1);
            ggml_metal_encoder_end_encoding(enc);
            ggml_metal_encoder_free(enc);
            if (getenv("MOESHIFT_CPU_SHEXP") != NULL && ctx->shexp_x_ev) [prev encodeSignalEvent:ctx->shexp_x_ev value:ctx->router_value];
            if (table) {
                encode_ops(ctx, gf, map + 1, split, prev, 2*QWEN4_ROUTER_BYTES);
            }
            atomic_store(&g_gpuprobe_ph, 1);
            gpuprobe_cb(prev);
            [prev commit];
            [ctx->cmd_bufs_ext addObject:[prev retain]];
            const int64_t t_enc_end = ggml_time_us();
            atomic_fetch_add(&g_cpuprobe_enc_us, t_enc_end - t_iter0);
            id<MTLCommandBuffer> ready = prev;
            if (!table) {
                ready = encode_range(ctx, gf, map + 1, split, false);
                atomic_store(&g_gpuprobe_ph, 2);
                gpuprobe_cb(ready);
                [ready commit];
                [ctx->cmd_bufs_ext addObject:[ready retain]];
            }
            const uint64_t shexp_val = moe_shexp_seq + 1;
            if (getenv("MOESHIFT_CPU_SHEXP") != NULL && ctx->shexp_ev) ctx->shexp_wait = shexp_val;
            uint64_t epoch = 0;
            void * data = split < end ? gf->nodes[split]->src[0]->data : NULL;
            void * ticket = les_io_lookup(data, &epoch);
            // A demand read advances its layer's event once. On an all-hit
            // layer we signal that same value ourselves after mapping the IDs.
            id<MTLCommandBuffer> late = ticket ? encode_range(ctx, gf, split, end, true) : nil;
            const int64_t start = ggml_time_us();
            int32_t ids[QWEN4_ROUTER_WORDS];
            uint32_t * words = ctx->router.contents;
            struct ggml_tensor slots = *t;
            // A standalone router graph returns its map as a regular tensor.
            // In split decode, both expert phases read the shared slot list.
            if (split < end) {
                slots.buffer = NULL;
                slots.data = words + QWEN4_ROUTER_WORDS;
            }
            for (int j = 0; j < (int) count;) {
                uint32_t word = __atomic_load_n(words + j, __ATOMIC_ACQUIRE);
                if ((word & ~255u) == args[1]) {
                    ids[j++] = word & 255;
                    continue;
                }
                if (ggml_time_us() - start > 3000) {
                    [prev waitUntilCompleted];
                    if (prev.status != MTLCommandBufferStatusCompleted ||
                            (__atomic_load_n(words + j, __ATOMIC_ACQUIRE) & ~255u) != args[1]) {
                        GGML_LOG_ERROR("%s: failed to read router IDs, Metal status %d\n", __func__, (int) prev.status);
                        memset(slots.data, 0, ggml_nbytes(t));
                        ctx->mapped.signaledValue = ctx->router_value;
                        ctx->cmd_buf_last = ready;
                        ctx->has_error = true;
                        return GGML_STATUS_FAILED;
                    }
                }
            }
            atomic_fetch_add(&g_cpuprobe_poll_us, ggml_time_us() - t_enc_end);
            if (getenv("MOESHIFT_CPU_SHEXP_SYNC") != NULL) [prev waitUntilCompleted];
            if (getenv("MOESHIFT_CPU_SHEXP_EVT") != NULL && ctx->shexp_x_ev) {
                const uint64_t want = ctx->router_value;
                while (ctx->shexp_x_ev.signaledValue < want) { }
            }
            struct ggml_tensor input = *src;
            input.buffer = NULL;
            input.data = ids;
            if (t->op == GGML_OP_MAP_CUSTOM1) {
                struct ggml_map_custom1_op_params p;
                memcpy(&p, t->op_params, sizeof(p));
                p.fun(&slots, &input, 0, 1, p.userdata);
            } else {
                struct ggml_map_custom2_op_params p;
                memcpy(&p, t->op_params, sizeof(p));
                struct ggml_tensor prediction = *pred;
                prediction.buffer = NULL;
                prediction.data = ids + n;
                p.fun(&slots, &input, &prediction, 0, 1, p.userdata);
            }
            if (!table) ctx->mapped.signaledValue = ctx->router_value;
            if (getenv("MOESHIFT_CPU_EXP") != NULL) {
                const int n_cpu = atoi(getenv("MOESHIFT_CPU_EXP"));
                const int il = moe_shexp_layer_of(t->name);
                if (n_cpu > 0 && il >= 0 && (int) n > n_cpu) {
                    cpu_exp_run(il, ids + ((int) n - n_cpu), n_cpu);
                }
            }
            if (getenv("MOESHIFT_CPU_SHEXP") != NULL && ctx->shexp_ev) {
                const int silk = moe_shexp_layer_of(t->name);
                moe_shexp_seq = shexp_val;
                if (getenv("MOESHIFT_CPU_SHEXP_ASYNC") != NULL) {
                    moe_shexp_post(silk, shexp_val, ctx->shexp_ev);
                } else {
                    const int sok = moe_shexp_run(silk, 4);
                    ctx->shexp_ev.signaledValue = shexp_val;
                    static int sprinted = 0;
                    if (sprinted < 10 || sok == 0) { sprinted++; fprintf(stderr, "[shexp-sig] il=%d ok=%d val=%llu\n", silk, sok, (unsigned long long) shexp_val); }
                }
            }
            if (ticket) {
                uint64_t next;
                les_io_lookup(data, &next);
                if (epoch == next) les_io_signal(ticket, les_io_begin(ticket));
            }
            if (cpuout_idx >= 0 && h_idx > split && h_idx < end && c_idx > h_idx && c_idx < end) {
                id<MTLCommandBuffer> cbA = encode_range(ctx, gf, split, h_idx + 1, false);
                gpuprobe_cb(cbA);
                [cbA commit];
                [ctx->cmd_bufs_ext addObject:[cbA retain]];
                id<MTLCommandBuffer> cbB1 = encode_range(ctx, gf, h_idx + 1, c_idx, false);
                gpuprobe_cb(cbB1);
                [cbB1 commit];
                [ctx->cmd_bufs_ext addObject:[cbB1 retain]];
                [cbA waitUntilCompleted];
                cpu_out_run(gf);
                id<MTLCommandBuffer> cbB2 = encode_range(ctx, gf, c_idx, end, false);
                gpuprobe_cb(cbB2);
                [cbB2 commit];
                [ctx->cmd_bufs_ext addObject:[cbB2 retain]];
                prev = cbB2;
                precommitted = 1;
            } else {
                prev = late ? late : encode_range(ctx, gf, split, end, false);
            }
            map = end;
            atomic_fetch_add(&g_cpuprobe_loop_us, ggml_time_us() - t_iter0);
            atomic_fetch_add(&g_cpuprobe_n, 1);
        }
        atomic_store(&g_gpuprobe_ph, 3);
        if (!precommitted) {
            gpuprobe_cb(prev);
            [prev commit];
            [ctx->cmd_bufs_ext addObject:[prev retain]];
        }
        ctx->cmd_buf_last = prev;
    }
    const char * dtn = getenv("MOESHIFT_DUMP_TENSOR");
    if (dtn) {
        static int dtn_done = 0;
        if (!dtn_done) {
            [ctx->cmd_buf_last waitUntilCompleted];
            int nd = 0;
            for (int i = 0; i < gf->n_nodes; ++i) {
                struct ggml_tensor * tn = gf->nodes[i];
                int want = 0;
                for (const char * w = dtn; *w; ) {
                    const char * e = strchr(w, ',');
                    const size_t wl = e ? (size_t) (e - w) : strlen(w);
                    if (wl && strncmp(tn->name, w, wl) == 0) { want = 1; break; }
                    if (!e) break;
                    w = e + 1;
                }
                if (!want) continue;
                char fn[256];
                snprintf(fn, sizeof(fn), "/tmp/golden_%s.bin", tn->name);
                FILE * f = fopen(fn, "wb");
                if (f) {
                    fwrite(tn->data, 1, ggml_nbytes(tn), f);
                    fclose(f);
                    fprintf(stderr, "[dump] %s %zu bytes -> %s\n", tn->name, (size_t) ggml_nbytes(tn), fn);
                    nd++;
                }
            }
            if (nd > 0) dtn_done = 1;
            else {
                static int dn = 0;
                if (dn < 3) { dn++; fprintf(stderr, "[dump] no match among %d nodes (names: %s ... %s)\n", gf->n_nodes, gf->nodes[gf->n_nodes/2]->name, gf->nodes[gf->n_nodes-1]->name); }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status compute_graph(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    if (ctx->has_error) {
        GGML_LOG_ERROR("%s: backend is in error state from a previous command buffer failure - recreate the backend to recover\n", __func__);
        return GGML_STATUS_FAILED;
    }

    // number of nodes encoded by the main thread (empirically determined)

    int n_main = MAX(64, 0.1*gf->n_nodes);
    // Keep the shared-expert prefix in a command buffer without an I/O dependency.
    bool ready_prefix = false;
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (strstr(gf->nodes[i]->name, "ffn_shexp") != NULL) ready_prefix = true;
        if (gf->nodes[i]->op == GGML_OP_MUL_MAT_ID && gf->nodes[i]->op_params[GGML_MOE_PHASE_PARAM] != GGML_MOE_PHASE_RESIDENT) {
            if (ready_prefix && i > 0) n_main = i;
            break;
        }
    }

    // number of threads in addition to the main thread
    const int n_cb = ctx->n_cb;

    // keep the memory wired
    ggml_metal_device_rsets_keep_alive(ctx->dev);

    // submit the ggml compute graph to the GPU by creating command buffers and encoding the ops in them
    // the first n_nodes_0 are encoded and submitted for processing directly by the calling thread
    // while these nodes are processing, we start n_cb threads to enqueue the rest of the nodes
    // each thread creates it's own command buffer and enqueues the ops in parallel
    //
    // tests on M1 Pro and M2 Ultra using LLaMA models, show that optimal values for n_cb are 1 or 2

    @autoreleasepool {
        ctx->gf = gf;

        ctx->n_nodes_0 = MIN(n_main, gf->n_nodes);
        ctx->n_nodes_1 = gf->n_nodes - ctx->n_nodes_0;

        ctx->n_nodes_per_cb = (ctx->n_nodes_1 + ctx->n_cb - 1) / ctx->n_cb;

        if (ctx->capture_compute >= 0) {
            ctx->capture_compute--;
        }

        const bool use_capture = ctx->capture_compute == 0;
        if (use_capture) {
            ctx->capture_compute = -1;

            // make sure all previous computations have finished before starting the capture
            if (ctx->cmd_buf_last) {
                [ctx->cmd_buf_last waitUntilCompleted];
                ctx->cmd_buf_last = nil;
            }

            if (!ctx->capture_started) {
                NSString * path = [NSString stringWithFormat:@"/tmp/perf-metal-%d.gputrace", getpid()];

                GGML_LOG_WARN("%s: capturing graph in %s\n", __func__, [path UTF8String]);

                // create capture scope
                id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
                ctx->capture_scope = [[MTLCaptureManager sharedCaptureManager] newCaptureScopeWithDevice:device];

                MTLCaptureDescriptor * descriptor = [MTLCaptureDescriptor new];
                descriptor.captureObject = ctx->capture_scope;
                descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
                descriptor.outputURL = [NSURL fileURLWithPath:path];

                NSError * error = nil;
                if (![[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:descriptor error:&error]) {
                    GGML_LOG_ERROR("%s: error: unable to start capture '%s'\n", __func__, [[error localizedDescription] UTF8String]);
                } else {
                    [ctx->capture_scope beginScope];
                    ctx->capture_started = true;
                }
            }
        }

        // short-hand
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);

        // the main thread commits the first few commands immediately
        // cmd_buf[n_cb]
        {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[n_cb].obj) {
                [ctx->cmd_bufs[n_cb].obj release];
            }
            ctx->cmd_bufs[n_cb].obj = cmd_buf;

            [cmd_buf enqueue];

            ctx->encode_async(n_cb);
        }

        // remember the command buffer for the next iteration
        ctx->cmd_buf_last = ctx->cmd_bufs[n_cb].obj;

        // prepare the rest of the command buffers asynchronously (optional)
        // cmd_buf[0.. n_cb)
        for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[cb_idx].obj) {
                [ctx->cmd_bufs[cb_idx].obj release];
            }
            ctx->cmd_bufs[cb_idx].obj = cmd_buf;

            // always enqueue the first two command buffers
            // enqueue all of the command buffers if we don't need to abort
            if (cb_idx < 2 || ctx->abort_callback == NULL) {
                [cmd_buf enqueue];

                // update the pointer to the last queued command buffer
                // this is needed to implement synchronize()
                ctx->cmd_buf_last = cmd_buf;
            }
        }

        dispatch_apply(n_cb, ctx->d_queue, ctx->encode_async);

        // for debugging: block until graph is computed
        //[ctx->cmd_buf_last waitUntilCompleted];

        // enter here only when capturing in order to wait for all computation to finish
        // otherwise, we leave the graph to compute asynchronously
        if (use_capture && ctx->capture_started) {
            // wait for completion and check status of each command buffer
            // needed to detect if the device ran out-of-memory for example (#1881)
            {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[n_cb].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, n_cb, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }

                    return GGML_STATUS_FAILED;
                }
            }

            for (int i = 0; i < n_cb; ++i) {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[i].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, i, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }

                    return GGML_STATUS_FAILED;
                }

                id<MTLCommandBuffer> next_buffer = (i + 1 < n_cb ? ctx->cmd_bufs[i + 1].obj : nil);
                if (!next_buffer) {
                    continue;
                }

                const bool next_queued = ([next_buffer status] != MTLCommandBufferStatusNotEnqueued);
                if (next_queued) {
                    continue;
                }

                if (ctx->abort_callback && ctx->abort_callback(ctx->abort_callback_data)) {
                    GGML_LOG_INFO("%s: command buffer %d aborted", __func__, i);
                    return GGML_STATUS_ABORTED;
                }

                [next_buffer commit];
            }

            [ctx->capture_scope endScope];
            [[MTLCaptureManager sharedCaptureManager] stopCapture];

            ctx->capture_started = false;
        }
    }

    return GGML_STATUS_SUCCESS;
}

#if defined(__aarch64__) && TARGET_OS_OSX && __has_include(<arm_sme.h>)
#include <arm_sme.h>
#include <stdatomic.h>
#include <sys/sysctl.h>

__attribute__((target("sme"))) __arm_locally_streaming
static bool sme_512(void) {
    return svcntw() == 16;
}

// These partitions are tuned for M4 Pro with shared, CPU-visible storage.
// Give SME at most 7/16 of the routed tiles, bounded by the panel workspace.
enum { SME_EXPERTS = 16 };
static int sme_tiles(int rows) { return rows*7/64; }

static bool sme_device(ggml_metal_device_t dev) {
    const struct ggml_metal_device_props * props = ggml_metal_device_get_props(dev);
    if (props->device_id != GGML_METAL_DEVICE_M4_PRO || !props->has_simdgroup_mm ||
            !props->use_shared_buffers || props->has_tensor) return false;

    static dispatch_once_t once;
    static bool supported;
    dispatch_once(&once, ^{
        int sme = 0;
        size_t size = sizeof(sme);
        supported = sysctlbyname("hw.optional.arm.FEAT_SME", &sme, &size, NULL, 0) == 0 && sme && sme_512();
    });
    return supported;
}

static int sme_columns(const struct ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) return 0;
    const bool routed = op->op == GGML_OP_MUL_MAT_ID;
    const int64_t n = op->ne[routed ? 2 : 1];
    if (op->op_params[GGML_MOE_PIPELINE_PARAM] != GGML_QWEN4_TILES || n < 1024 || n > 4096 ||
            op->src[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous(op->src[1]) ||
            !ggml_is_contiguous_rows(op->src[0]) || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) ||
            op->src[0]->nb[1] != ggml_row_size(op->src[0]->type, op->src[0]->ne[0])) return 0;
    const int64_t k = op->src[0]->ne[0], m = op->ne[0];
    if (routed) {
        if (op->src[0]->ne[2] != 256 || op->ne[1] != 8 || op->ne[3] != 1 ||
                op->op_params[GGML_MOE_PHASE_PARAM] != GGML_MOE_PHASE_ALL ||
                op->src[2]->type != GGML_TYPE_I32 || op->src[2]->ne[0] != 8 || !ggml_is_contiguous(op->src[2]) ||
                op->src[0]->nb[2] > UINT32_MAX/256 ||
                !((k == 2048 && m == 512 && op->src[1]->ne[1] == 1) ||
                  (k == 512 && m == 2048 && op->src[1]->ne[1] == 8))) return 0;
    } else if (!ggml_is_matrix(op) ||
            !((k == 2048 && (m == 12288 || m == 8192)) || (k == 4096 && m == 2048) ||
              (k == 8192 && m == 260 && op->src[0]->type == GGML_TYPE_Q8_0))) return 0;
    switch (op->src[0]->type) {
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q8_0: break;
        default: return 0;
    }
    if (routed) return (int)m;
    // Leave whole 64-column tiles on Metal. The final HC panel contains
    // four valid columns after the two complete 32-column SME panels.
    if (m == 260) return 96;
    if (k == 4096) return 896;
    return m == 12288 ? 5120 : 3328;
}

size_t ggml_metal_sme_scratch(ggml_metal_device_t dev, const struct ggml_tensor * op) {
    int cols = sme_columns(op);
    if (!cols || !sme_device(dev)) return 0;
    int rows = (int)op->ne[1];
    if (op->op == GGML_OP_MUL_MAT_ID) {
        cols *= SME_EXPERTS;
        rows = sme_tiles((int)op->ne[2])*32;
    }
    return sizeof(__fp16)*op->src[0]->ne[0]*(cols + GGML_PAD(rows, 32));
}

// Send full tiles from the busiest experts to SME. The existing compact
// Metal kernel handles the tails and the other experts in the same pass.
static int split_routes(const uint32_t * ids, int n, uint32_t * table, uint32_t * gpu, uint32_t * cpu, int * packed) {
    int count[256] = {0}, take[256] = {0}, start[256], base[256];
    for (int i = 0; i < 8*n; ++i) {
        if (ids[i] >= 256) return -1;
        ++count[ids[i]];
    }
    int used = 0;
    *packed = 0;
    for (int j = 0; j < SME_EXPERTS && used < sme_tiles(n); ++j) {
        int best = -1;
        for (int i = 0; i < 256; ++i) {
            if (!take[i] && count[i] >= 32 && (best < 0 || count[i] > count[best])) best = i;
        }
        if (best < 0) break;
        table[1 + j] = best;
        *packed = j+1;
        start[best] = used;
        take[best] = MIN(count[best]/32, sme_tiles(n)-used)*32;
        for (int t = 0; t < take[best]; t += 32) cpu[33*used++] = (32 << 8) | j;
    }
    int tiles = 0;
    for (int i = 0; i < 256; ++i) {
        base[i] = tiles;
        for (int j = take[i]; j < count[i]; j += 32) gpu[33*tiles++] = (MIN(32, count[i]-j) << 8) | i;
        count[i] = 0;
    }
    table[0] = tiles;
    for (int i = 0; i < 8*n; ++i) {
        const int e = ids[i], j = count[e]++;
        if (j < take[e]) cpu[(start[e] + j/32)*33 + j%32 + 1] = i;
        else gpu[(base[e] + (j-take[e])/32)*33 + j%32 + 1] = i;
    }
    return used;
}

// Each 32x32 tile keeps one FP32 accumulator per output. The widening
// FP16 outer product groups pairs of terms and changes the rounding.
__attribute__((target("sme"))) __arm_new("za") __arm_locally_streaming
static void sme_rows(const __fp16 * x, const __fp16 * w, float * dst, int k, int cols, int rows, int stride, int part, const uint32_t * tiles) {
    const svbool_t all = svptrue_b32();
    const int height = cols < 128 ? 64 : 256;
    const int panel = part/((cols+127)/128)*height;
    const int column = part%((cols+127)/128)*128;
    for (int j = column; j < MIN(cols, column + 128); j += 32) {
        for (int i = panel; i < MIN(rows, panel + height); i += 32) {
            const __fp16 * a = x + i*k;
            const uint32_t * tile = tiles ? tiles + i/32*33 : NULL;
            const int expert = tile ? (tile[0] & 255) : 0;
            const __fp16 * b = w + (expert*cols + j)*k;
            svzero_za();
            for (int p = 0; p < k; ++p) {
                const svfloat16_t xx = svld1_f16(svptrue_b16(), a + p*32);
                const svfloat16_t ww = svld1_f16(svptrue_b16(), b + p*32);
                const svfloat32_t x0 = svcvt_f32_f16_x(all, xx);
                const svfloat32_t x1 = svcvtlt_f32_f16_x(all, xx);
                const svfloat32_t w0 = svcvt_f32_f16_x(all, ww);
                const svfloat32_t w1 = svcvtlt_f32_f16_x(all, ww);
                svmopa_za32_f32_m(0, all, all, x0, w0);
                svmopa_za32_f32_m(1, all, all, x0, w1);
                svmopa_za32_f32_m(2, all, all, x1, w0);
                svmopa_za32_f32_m(3, all, all, x1, w1);
            }
            for (int r = 0; r < MIN(16, rows-i); ++r) {
                float * y = dst + (tile ? tile[1+r] : i+r)*stride + j;
                if (cols == 96 && j == 64) {
                    const svbool_t tail = svwhilelt_b32((uint32_t)0, (uint32_t)4);
                    svst1_hor_za32(0, r, tail, y);
                    if (i+r+16 < rows) svst1_hor_za32(2, r, tail, y+16*stride);
                    continue;
                }
                svst1_hor_za32(0, r, all, y);
                svst1_hor_za32(1, r, all, y + 16);
                if (i+r+16 < rows) {
                    float * z = dst + (tile ? tile[17+r] : i+r+16)*stride + j;
                    svst1_hor_za32(2, r, all, z);
                    svst1_hor_za32(3, r, all, z + 16);
                }
            }
        }
    }
}

static enum ggml_status compute_prefill(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    int start = 0;
    if (ctx->has_error || ctx->capture_compute >= 0 || !sme_device(ctx->dev)) {
        return compute_graph(ctx, gf);
    }
    for (int i = 0; i < gf->n_nodes; ++i) {
        const struct ggml_tensor * t = gf->nodes[i];
        const int cols = sme_columns(t);
        if (!cols || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
        const bool routed = t->op == GGML_OP_MUL_MAT_ID;
        const int n = (int)t->ne[routed ? 2 : 1], stride = (int)t->ne[0], k = (int)t->src[0]->ne[0];
        int rows = n, packed = 1, mapped = 0;
        const int first = stride == 260 ? 192 : stride - cols;
        struct ggml_metal_buffer_id out = ggml_metal_get_buffer_id(t);
        id<MTLBuffer> buffer = out.metal;
        if (!buffer || buffer.storageMode != MTLStorageModeShared) continue;
        float * dst = (float *) ((uint8_t *)buffer.contents + out.offs) + first;
        out.offs += ggml_nbytes(t);
        struct ggml_metal_buffer_id table = out, routes = out, slots = {0};
        if (routed) {
            slots = ggml_metal_get_buffer_id(t->src[2]);
            if (!slots.metal || [(id<MTLBuffer>)slots.metal storageMode] != MTLStorageModeShared) continue;
            out.offs += ggml_metal_op_mul_mat_id_extra_tpe(t);
            // Both tile lists fit in the existing ID scratch (256 words per token).
            routes.offs = out.offs + ((n*8 + 31)/32 + 256)*33*sizeof(uint32_t);
            out.offs += ggml_metal_op_mul_mat_id_extra_ids(t);
            GGML_ASSERT(routes.offs + sme_tiles(n)*33*sizeof(uint32_t) <= out.offs);
        }
        if (out.offs + ggml_metal_sme_scratch(ctx->dev, t) > buffer.length) continue;
        @autoreleasepool {
            char name[80];
            snprintf(name, sizeof(name), "kernel_qwen4_panels_%s", ggml_type_name(t->src[0]->type));
            struct ggml_metal_pipeline_with_params pack = ggml_metal_library_get_pipeline(ctx->lib, name);
            if (!pack.pipeline) pack = ggml_metal_library_compile_pipeline(ctx->lib, name, name, NULL);
            if (!pack.pipeline) continue;
            if (start < i) {
                struct ggml_cgraph head = ggml_graph_view(gf, start, i);
                enum ggml_status status = compute_graph(ctx, &head);
                ctx->gf = gf;
                if (status != GGML_STATUS_SUCCESS) return status;
            }
            uint32_t * map = (uint32_t *) ((uint8_t *)buffer.contents + table.offs);
            uint32_t * tiles = NULL;
            if (routed) {
                ggml_metal_synchronize(ctx);
                if (ctx->has_error) return GGML_STATUS_FAILED;
                const uint32_t * ids = (const uint32_t *) ((uint8_t *)[(id<MTLBuffer>)slots.metal contents] + slots.offs);
                tiles = (uint32_t *) ((uint8_t *)buffer.contents + routes.offs);
                rows = split_routes(ids, n, map, map+256, tiles, &packed)*32;
                if (rows <= 0 || !map[0]) {
                    GGML_LOG_ERROR("%s: invalid expert tile list for %s\n", __func__, t->name);
                    return GGML_STATUS_FAILED;
                }
                mapped = (int) map[0];
            }
            id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
            id<MTLCommandBuffer> prep = [queue commandBuffer];
            if (routed) {
                uint64_t value = 0;
                void * ticket = les_io_lookup(t->src[0]->data, &value);
                if (ticket) les_io_encode_wait(ticket, value, prep);
            }
            ggml_metal_encoder_t enc = ggml_metal_encoder_init(prep, false);
            struct ggml_metal_buffer_id w = ggml_metal_get_buffer_id(t->src[0]);
            w.offs += first*t->src[0]->nb[1];
            uint32_t dims[] = { k, rows, cols*packed, (uint32_t)t->src[0]->nb[1] };
            uint32_t moe[] = { routed ? cols : 0, (uint32_t)t->src[0]->nb[2], (uint32_t)t->src[1]->ne[1], stride - first };
            ggml_metal_encoder_set_pipeline(enc, pack);
            ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
            ggml_metal_encoder_set_buffer(enc, w, 1);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(t->src[1]), 2);
            ggml_metal_encoder_set_buffer(enc, out, 3);
            ggml_metal_encoder_set_bytes(enc, moe, sizeof(moe), 4);
            ggml_metal_encoder_set_buffer(enc, table, 5);
            ggml_metal_encoder_set_buffer(enc, routes, 6);
            ggml_metal_encoder_dispatch_threadgroups(enc, k/64, (rows + cols*packed + 31)/32, 1, 128, 1, 1);
            ggml_metal_encoder_end_encoding(enc);
            ggml_metal_encoder_free(enc);
            [prep commit];

            id<MTLCommandBuffer> mm = [queue commandBuffer];
            ggml_metal_op_t op = ggml_metal_op_init(ctx->dev, mm, gf, i, i+1, false, false, false, 0, 0);
            if (routed) ggml_metal_op_mul_mat_id(op, 0, mapped);
            else ggml_metal_op_mul_mat(op, 0, stride-first);
            ggml_metal_op_free(op);
            [mm commit];
            [prep waitUntilCompleted];
            ggml_metal_synchronize(ctx);
            if (ctx->has_error || prep.status != MTLCommandBufferStatusCompleted) {
                [mm waitUntilCompleted];
                GGML_LOG_ERROR("%s: panel preparation failed for %s\n", __func__, t->name);
                ctx->has_error = true;
                return GGML_STATUS_FAILED;
            }
            const __fp16 * panels = (const __fp16 *) ((uint8_t *)buffer.contents + out.offs);
            const int jobs = cols < 128 ? (rows+63)/64 : (cols/128)*((rows+255)/256);
            __block atomic_int next = 0;
            dispatch_apply(5, DISPATCH_APPLY_AUTO, ^(size_t worker) {
                GGML_UNUSED(worker);
                for (;;) {
                    const int part = atomic_fetch_add_explicit(&next, 1, memory_order_relaxed);
                    if (part >= jobs) break;
                    sme_rows(panels + packed*cols*k, panels, dst, k, cols, rows, stride, part, tiles);
                }
            });
            [mm waitUntilCompleted];
            if (mm.status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: Metal projection failed for %s\n", __func__, t->name);
                ctx->has_error = true;
                return GGML_STATUS_FAILED;
            }
            start = i+1;
        }
    }
    if (start == 0) return compute_graph(ctx, gf);
    if (start == gf->n_nodes) return GGML_STATUS_SUCCESS;
    struct ggml_cgraph tail = ggml_graph_view(gf, start, gf->n_nodes);
    enum ggml_status status = compute_graph(ctx, &tail);
    ctx->gf = gf;
    return status;
}
#else
size_t ggml_metal_sme_scratch(ggml_metal_device_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);
    GGML_UNUSED(op);
    return 0;
}
static enum ggml_status compute_prefill(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    return compute_graph(ctx, gf);
}
#endif

enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    const int64_t t_enter_us = ggml_time_us();
    static long long probe_self_us = 0;
    static double probe_t0 = 0;
    static long long probe_ns0 = 0, probe_n0 = 0, probe_ops0 = 0, probe_dsp0 = 0;
    static int probe_c = 0;
    enum ggml_status st;
    if (!ctx->has_error) {
        const int map = next_decode_map(gf, 0);
        if (map < gf->n_nodes) {
            ggml_metal_device_rsets_keep_alive(ctx->dev);
            st = decode_layers(ctx, gf, map);
            goto probe_done;
        }
    }
    st = compute_prefill(ctx, gf);
probe_done:
    probe_self_us += ggml_time_us() - t_enter_us;
    if (getenv("MOESHIFT_GPU_PROBE") && (++probe_c % 64) == 0) {
        const double now = ggml_time_us() / 1000.0;
        const long long ns = atomic_load(&g_gpuprobe_ns), n = atomic_load(&g_gpuprobe_n);
        const long long op = atomic_load(&g_gpuprobe_ops);
        const long long dsp = atomic_load(&ggml_metal_dispatch_count);
        if (probe_t0 > 0) {
            fprintf(stderr, "[gpu_probe] calls=%d dt_wall=%.0fms self=%.0fms busy=%.1fms bufs=%lld avg=%.3fms ops=%lld opms=%.4f dsp=%lld dms=%.4f\n",
                probe_c, now - probe_t0, (double) probe_self_us/1000.0, (double)(ns - probe_ns0)/1e6, n - probe_n0,
                n > probe_n0 ? (double)(ns - probe_ns0)/1e6/(double)(n - probe_n0) : 0.0,
                op - probe_ops0,
                (op > probe_ops0) ? (double)(ns - probe_ns0)/1e6/(double)(op - probe_ops0) : 0.0,
                dsp - probe_dsp0,
                (dsp > probe_dsp0) ? (double)(ns - probe_ns0)/1e6/(double)(dsp - probe_dsp0) : 0.0);
            fprintf(stderr, "[gpu_ph] pre=%.1f/%lld router=%.1f/%lld ready=%.1f/%lld late=%.1f/%lld\n",
                (double)atomic_load(&g_gpuprobe_ph_ns[0])/1e6, atomic_load(&g_gpuprobe_ph_n[0]),
                (double)atomic_load(&g_gpuprobe_ph_ns[1])/1e6, atomic_load(&g_gpuprobe_ph_n[1]),
                (double)atomic_load(&g_gpuprobe_ph_ns[2])/1e6, atomic_load(&g_gpuprobe_ph_n[2]),
                (double)atomic_load(&g_gpuprobe_ph_ns[3])/1e6, atomic_load(&g_gpuprobe_ph_n[3]));
            fprintf(stderr, "[cpu_probe] enc=%.1fms poll=%.1fms loop=%.1fms n=%lld\n",
                (double)atomic_load(&g_cpuprobe_enc_us)/1000.0,
                (double)atomic_load(&g_cpuprobe_poll_us)/1000.0,
                (double)atomic_load(&g_cpuprobe_loop_us)/1000.0,
                atomic_load(&g_cpuprobe_n));
            if (getenv("MOESHIFT_GPU_TCLASS") != NULL) {
                uint64_t ts[4096];
                const int tn = ggml_metal_prof_read(ts, 4096);
                if (tn > 1) {
                    double sum[256]; int cnt[256];
                    memset(sum, 0, sizeof(sum)); memset(cnt, 0, sizeof(cnt));
                    for (int ti = 0; ti + 1 < tn; ++ti) {
                        const int op = (g_tclass_op[ti] >= 0 && g_tclass_op[ti] < 256) ? g_tclass_op[ti] : 0;
                        sum[op] += (double)(ts[ti+1] - ts[ti]);
                        cnt[op]++;
                    }
                    for (int k = 0; k < 10; ++k) {
                        int best = -1;
                        for (int o = 0; o < 256; ++o) if (sum[o] > 0 && (best < 0 || sum[o] > sum[best])) best = o;
                        if (best < 0) break;
                        fprintf(stderr, "[tclass] %-14s n=%-5d %12.0f raw\n", ggml_op_name((enum ggml_op) best), cnt[best], sum[best]);
                        sum[best] = 0;
                    }
                }
                ggml_metal_prof_reset();
            }
        }
        atomic_store(&g_cpuprobe_enc_us, 0); atomic_store(&g_cpuprobe_poll_us, 0); atomic_store(&g_cpuprobe_loop_us, 0); atomic_store(&g_cpuprobe_n, 0);
        for (int pi = 0; pi < 4; ++pi) { atomic_store(&g_gpuprobe_ph_ns[pi], 0); atomic_store(&g_gpuprobe_ph_n[pi], 0); }
        probe_self_us = 0;
        probe_t0 = now; probe_ns0 = ns; probe_n0 = n; probe_ops0 = op; probe_dsp0 = dsp;
    }
    return st;
}

void ggml_metal_graph_optimize(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    // The CPU writes these IDs before the preceding command buffer retires.
    // Keep them out of GPU scratch for the entire graph, even without reordering.
    for (int i = next_decode_map(gf, 0); i < gf->n_nodes; i = next_decode_map(gf, i + 1)) {
        ggml_set_input(gf->nodes[i]);
        ggml_set_output(gf->nodes[i]);
    }

    if (ctx->use_graph_optimize) {

        int map = next_decode_map(gf, 0);
        if (map < gf->n_nodes) {
            struct ggml_cgraph head = ggml_graph_view(gf, 0, map);
            ggml_graph_optimize(&head);
            while (map < gf->n_nodes) {
                const int end = next_decode_map(gf, map + 1);
                const int split = next_missing(gf, map + 1, end);
                struct ggml_cgraph ready = ggml_graph_view(gf, map + 1, split);
                struct ggml_cgraph late = ggml_graph_view(gf, split, end);
                ggml_graph_optimize(&ready);
                ggml_graph_optimize(&late);
                map = end;
            }
            return;
        }

        // Readiness is an external dependency: the generic memory-only reorder
        // cannot move late kernels into the ready prefix's command buffer.
        int boundary = -1;
        for (int i = 0; i < gf->n_nodes; ++i) {
            if (gf->nodes[i]->op == GGML_OP_MUL_MAT_ID && gf->nodes[i]->op_params[GGML_MOE_PHASE_PARAM] == GGML_MOE_PHASE_MISSING) {
                boundary = i;
                break;
            }
        }
        if (boundary > 0) {
            struct ggml_cgraph ready = ggml_graph_view(gf, 0, boundary);
            struct ggml_cgraph late = ggml_graph_view(gf, boundary, gf->n_nodes);
            ggml_graph_optimize(&ready);
            ggml_graph_optimize(&late);
        } else {
            ggml_graph_optimize(gf);
        }
    }

    //printf("%s: graph optimize took %.3f ms\n", __func__, (ggml_time_us() - t_start) / 1000.0);
}

void ggml_metal_event_record(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_signal(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_event_wait(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_wait(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

ggml_metal_event_t ggml_metal_get_ev_cpy(ggml_metal_t ctx) {
    return ctx->ev_cpy;
}

void ggml_metal_set_n_cb(ggml_metal_t ctx, int n_cb) {
    if (ctx->n_cb != n_cb) {
        ctx->n_cb = MIN(n_cb, GGML_METAL_MAX_COMMAND_BUFFERS);

        if (ctx->n_cb > 2) {
            GGML_LOG_WARN("%s: n_cb = %d, using n_cb > 2 is not recommended and can degrade the performance in some cases\n", __func__, n_cb);
        }
    }

    if (ctx->encode_async) {
        Block_release(ctx->encode_async);
    }

    ctx->encode_async = Block_copy(^(size_t iter) {
        const int cb_idx = iter;
        const int n_cb_l = ctx->n_cb;

        const int n_nodes_0 = ctx->n_nodes_0;
        const int n_nodes_1 = ctx->n_nodes_1;

        const int n_nodes_per_cb = ctx->n_nodes_per_cb;

        int idx_start = 0;
        int idx_end   = n_nodes_0;

        if (cb_idx < n_cb_l) {
            idx_start = n_nodes_0 + (                                         (cb_idx + 0) * n_nodes_per_cb);
            idx_end   = n_nodes_0 + (MIN((cb_idx == n_cb_l - 1) ? n_nodes_1 : (cb_idx + 1) * n_nodes_per_cb, n_nodes_1));
        }

        id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;


        // Queue a GPU-side dependency before creating the compute encoder.
        // Host encoding and later independent work can proceed immediately.
        void * previous = NULL;
        for (int i = idx_start; i < idx_end; ++i) {
            const struct ggml_tensor * op = ctx->gf->nodes[i];
            if (op->op == GGML_OP_MUL_MAT_ID && op->op_params[GGML_MOE_PHASE_PARAM] != GGML_MOE_PHASE_RESIDENT) {
                uint64_t value = 0;
                void * ticket = les_io_lookup(op->src[0]->data, &value);
                if (ticket && ticket != previous) {
                    les_io_encode_wait(ticket, value, cmd_buf);
                    previous = ticket;
                }
            }
        }

        ggml_metal_op_t ctx_op = ggml_metal_op_init(
            ctx->dev,
            cmd_buf,
            ctx->gf,
            idx_start,
            idx_end,
            ctx->use_fusion,
            ctx->use_concurrency,
            ctx->capture_started,
            ctx->debug_graph,
            ctx->debug_fusion);

        for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
            const int res = ggml_metal_op_encode(ctx_op, idx);
            if (res == 0) {
                break;
            }

            idx += res - 1;
        }

        ggml_metal_op_free(ctx_op);

        if (cb_idx < 2 || ctx->abort_callback == NULL) {
            [cmd_buf commit];
        }
    });
}

void ggml_metal_set_abort_callback(ggml_metal_t ctx, ggml_abort_callback abort_callback, void * user_data) {
    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = user_data;
}

bool ggml_metal_supports_family(ggml_metal_t ctx, int family) {
    GGML_ASSERT(ctx->dev != nil);

    id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);

    return [device supportsFamily:(MTLGPUFamilyApple1 + family - 1)];
}

void ggml_metal_capture_next_compute(ggml_metal_t ctx) {
    ctx->capture_compute = 1;
}
