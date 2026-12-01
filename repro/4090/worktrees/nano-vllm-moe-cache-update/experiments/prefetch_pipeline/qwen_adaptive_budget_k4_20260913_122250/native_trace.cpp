// Experiment-only adapter for the SHA256-pinned kt-kernel 0.6.2.post4 ABI.
// No installed library or executable code is modified. The original native
// TaskQueue::enqueue and AVX2BF16 forward body still execute on their original
// threads. Only profiled forward callbacks are replaced with annotated calls.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <nvtx3/nvToolsExt.h>

using Enqueue = void (*)(void*, const std::function<void()>&);
using Forward = void (*)(void*, int*, int, int64_t*, float*, void*, void*, bool);
using Sync = void (*)(void*, size_t);
struct OriginalArgs {
    void* cpuinfer; void* moe; int* batch; int topk;
    int64_t* ids; float* weights; void* input; void* output; bool incremental;
};
static_assert(sizeof(OriginalArgs) == 72);
static_assert(offsetof(OriginalArgs, ids) == 32);
static std::atomic<bool> enabled{false};
struct Wrapped {
    void* cpuinfer; // CPUInfer overwrites the first pointer before submission.
    void (*original_callback)(void*);
    OriginalArgs* args;
    Enqueue enqueue;
    Forward forward;
    bool* gpu_mask;
    int layer;
};
extern "C" void trace_enabled(int value) { enabled.store(value != 0); }
extern "C" void trace_callback(void* opaque) {
    auto* w = static_cast<Wrapped*>(opaque);
    w->args->cpuinfer = w->cpuinfer;
    if (!enabled.load(std::memory_order_relaxed)) {
        w->original_callback(w->args);
        return;
    }
    char queue_label[80];
    snprintf(queue_label, sizeof(queue_label), "cpu_queue:L%d", w->layer);
    auto queue_range = nvtxRangeStartA(queue_label);
    std::function<void()> body = [w, queue_range]() {
        nvtxRangeEnd(queue_range);
        auto* a = w->args;
        int routes = 0;
        for (int i = 0; i < *a->batch * a->topk; ++i) {
            auto expert = a->ids[i];
            if (expert >= 0 && !w->gpu_mask[expert]) ++routes;
        }
        char label[96];
        snprintf(label, sizeof(label), "cpu_expert:L%d:B%d:R%d", w->layer, *a->batch, routes);
        nvtxRangePushA(label);
        w->forward(a->moe, a->batch, a->topk, a->ids, a->weights,
                   a->input, a->output, a->incremental);
        nvtxRangePop();
    };
    void* task_queue = static_cast<void**>(w->cpuinfer)[1];
    w->enqueue(task_queue, body);
}
extern "C" void* trace_wrap(uintptr_t callback, uintptr_t args, uintptr_t base,
                            uintptr_t mask, int layer) {
    // Addresses validated against the pinned binary and recorded disassembly.
    return new Wrapped{nullptr, reinterpret_cast<void(*)(void*)>(callback),
        reinterpret_cast<OriginalArgs*>(args), reinterpret_cast<Enqueue>(base + 0x2f70b0),
        reinterpret_cast<Forward>(base + 0xdd540), reinterpret_cast<bool*>(mask), layer};
}
struct WrappedSync {
    void* cpuinfer;
    Sync sync;
    size_t remaining;
    int layer;
};
extern "C" void trace_sync_callback(void* opaque) {
    auto* w = static_cast<WrappedSync*>(opaque);
    bool record = enabled.load(std::memory_order_relaxed);
    if (record) {
        char label[64];
        snprintf(label, sizeof(label), "cpu_result_sync:L%d", w->layer);
        nvtxRangePushA(label);
    }
    w->sync(static_cast<void**>(w->cpuinfer)[1], w->remaining);
    if (record) nvtxRangePop();
}
extern "C" void* trace_wrap_sync(uintptr_t base, size_t remaining, int layer) {
    return new WrappedSync{nullptr, reinterpret_cast<Sync>(base + 0x2f7160), remaining, layer};
}
