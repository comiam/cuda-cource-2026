#pragma once

#include "device.h"

// Захват сохраняет вызовы CUDA с текущими аргументами, включая адреса буферов.
class TrainingGraph {
 public:
  template <class Work>
  void Run([[maybe_unused]] int epoch, const Work& work) {
#if TRAINING_GRAPHS
    // Первая эпоха прогревает cuDNN на всех размерах батча.
    if (epoch > 0) {
      if (!exec_) {
        Capture(work);
      }
      Cuda(cudaGraphLaunch(exec_.get(), cudaStreamPerThread));
      ++launches_;
      return;
    }
#endif
    work();
  }

#if TRAINING_GRAPHS
  long long Launches() const { return launches_; }

 private:
  long long launches_ = 0;

  template <class Work>
  void Capture(const Work& work) {
    cudaGraph_t graph = nullptr;
    Cuda(cudaStreamBeginCapture(cudaStreamPerThread,
                                cudaStreamCaptureModeThreadLocal));
    try {
      work();
    } catch (...) {
      // Завершаем захват и при ошибке одного из запусков.
      cudaStreamEndCapture(cudaStreamPerThread, &graph);
      if (graph) {
        cudaGraphDestroy(graph);
      }
      throw;
    }
    Cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    cudaGraphExec_t executable = nullptr;
    const auto status = cudaGraphInstantiateWithFlags(&executable, graph, 0);
    cudaGraphDestroy(graph);
    Cuda(status);
    exec_.reset(executable);
  }

  std::unique_ptr<std::remove_pointer_t<cudaGraphExec_t>,
                  decltype(&cudaGraphExecDestroy)>
      exec_{nullptr, cudaGraphExecDestroy};
#endif
};
