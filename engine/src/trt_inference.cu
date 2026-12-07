#include "trt_inference.hpp"
#include <NvInferRuntime.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void checked(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
struct Logger : nvinfer1::ILogger {
  void log(Severity severity, const char *message) noexcept override {
    if (severity <= Severity::kWARNING) std::cerr << "TensorRT: " << message << '\n';
  }
};
struct Stream {
  cudaStream_t value=nullptr;
  Stream() { checked(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking)); }
  ~Stream() { if(value) {cudaStreamSynchronize(value);cudaStreamDestroy(value);} }
  operator cudaStream_t() const {return value;}
};
template<class T, bool host = false> struct Buffer {
  T *ptr = nullptr;
  explicit Buffer(size_t count) {
    if (!count) return;
    if constexpr(host) checked(cudaMallocHost(reinterpret_cast<void **>(&ptr), count * sizeof(T)));
    else checked(cudaMalloc(reinterpret_cast<void **>(&ptr), count * sizeof(T)));
  }
  ~Buffer() {
    if (!ptr) return;
    if constexpr(host) cudaFreeHost(ptr);
    else cudaFree(ptr);
  }
  Buffer(const Buffer &) = delete;
};
__device__ float sum256(float value, float *work) {
  int lane = threadIdx.x;
  work[lane] = value; __syncthreads();
  for(int width = 128; width; width >>= 1) {
    if(lane < width) work[lane] += work[lane + width];
    __syncthreads();
  }
  float result = work[0]; __syncthreads(); return result;
}
__device__ int best256(float value, bool eligible, float *work, int *indices) {
  int lane = threadIdx.x;
  work[lane] = eligible ? value : -INFINITY;
  indices[lane] = eligible ? lane : 256; __syncthreads();
  for(int width = 128; width; width >>= 1) {
    if(lane < width && (work[lane + width] > work[lane] ||
       (work[lane + width] == work[lane] && indices[lane + width] < indices[lane]))) {
      work[lane] = work[lane + width]; indices[lane] = indices[lane + width];
    }
    __syncthreads();
  }
  int result = indices[0]; __syncthreads(); return result;
}
// Stable legal top-five and the existing Q/WDL fusion formula, no search change.
__global__ void fuse_heads(const float *policy, const float *qvalues,
    const float *wdl, const int32_t *ids, float *output, float *raw) {
  int row = blockIdx.x, lane = threadIdx.x;
  __shared__ float work[256], maximum, value, confidence, w[3];
  __shared__ int indices[256], old;
  bool legal = ids[row * 256 + lane] >= 0, selected = false;
  float p = legal ? policy[row * 256 + lane] : -1e9f;
  float q = qvalues[row * 256 + lane];
  for(int k = 0; k < 5; ++k) {
    int best = best256(p, legal && !selected, work, indices);
    if(k == 0 && lane == 0) { maximum = work[0]; old = best; }
    selected = selected || lane == best; __syncthreads();
  }
  bool supported = selected && legal && p >= maximum - 3.f;
  float exponential = legal ? __expf(p - maximum) : 0.f;
  float probability = exponential / sum256(exponential, work);
  float weight = supported ? probability : 0.f;
  weight /= sum256(weight, work);
  float mean = sum256(weight * q, work);
  if(lane == 0) {
    float maximum_w = fmaxf(wdl[row * 3], fmaxf(wdl[row * 3 + 1], wdl[row * 3 + 2]));
    float total = 0.f;
    for(int k = 0; k < 3; ++k) { w[k] = __expf(wdl[row * 3 + k] - maximum_w); total += w[k]; }
    float entropy = 0.f;
    for(int k = 0; k < 3; ++k) { w[k] /= total; entropy -= w[k] * __logf(fmaxf(w[k], 1e-8f)); }
    value = w[0] - w[2];
    confidence = fminf(1.f, fmaxf(0.f, 1.f - entropy / 1.0986122886681098f));
  }
  __syncthreads();
  float fused = p + 2.f * (.25f + .75f * confidence) * (q - mean) * float(supported);
  output[row * 515 + lane] = fused;
  output[row * 515 + 256 + lane] = supported ? .5f * q + .5f * value : NAN;
  raw[row * 515 + lane] = p;
  raw[row * 515 + 256 + lane] = q;
  int best = best256(fused, legal, work, indices);
  float support_count = sum256(float(supported), work);
  if(lane == 0) {
    output[row * 515 + 512] = value;
    output[row * 515 + 513] = support_count;
    output[row * 515 + 514] = best != old;
    for(int k = 0; k < 3; ++k) raw[row * 515 + 512 + k] = w[k];
  }
}
// QPriorPlayer semantics: all legal actions, WDL value, no virtual Q visits.
__global__ void q_prior_heads(const float *policy, const float *qvalues,
    const float *wdl, const int32_t *ids, float *output, float *raw, float beta) {
  int row=blockIdx.x, lane=threadIdx.x;
  __shared__ float work[256], maximum;
  __shared__ int indices[256];
  bool legal=ids[row*256+lane]>=0;
  float p=legal ? policy[row*256+lane] : -1e9f;
  float q=qvalues[row*256+lane];
  int old=best256(p,legal,work,indices);
  if(lane==0) maximum=work[0];
  __syncthreads();
  float exponential=legal ? __expf(p-maximum) : 0.f;
  float probability=exponential/sum256(exponential,work);
  float mean=sum256(legal ? probability*q : 0.f,work);
  float fused=legal ? p+beta*(q-mean) : -1e9f;
  output[row*515+lane]=fused;
  output[row*515+256+lane]=NAN;
  raw[row*515+lane]=p;
  raw[row*515+256+lane]=q;
  int best=best256(fused,legal,work,indices);
  if(lane==0) {
    float maximum_w=fmaxf(wdl[row*3],fmaxf(wdl[row*3+1],wdl[row*3+2]));
    float w[3],total=0.f;
    for(int k=0;k<3;++k) {w[k]=__expf(wdl[row*3+k]-maximum_w);total+=w[k];}
    for(int k=0;k<3;++k) raw[row*515+512+k]=w[k]/total;
    output[row*515+512]=(w[0]-w[2])/total;
    output[row*515+513]=0.f;
    output[row*515+514]=best!=old;
  }
}
// Keep the original 256-lane summation order for bitwise-stable priors.
// Each warp owns one position. The first three reductions stay in registers.
__device__ float row_sum(const float (&v)[8]) {
  float even = (v[0] + v[4]) + (v[2] + v[6]);
  float odd = (v[1] + v[5]) + (v[3] + v[7]);
  float sum = even + odd;
  for (int delta = 16; delta; delta >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, delta);
  return __shfl_sync(0xffffffff, sum, 0);
}

__global__ void search_q_prior(const float *policy, const float *q, const float *wdl,
                               const int32_t *ids, float *output, float beta) {
  const int row = blockIdx.x, lane = threadIdx.x;
  float logits[8], weights[8], weighted_q[8];
  bool legal[8];
  float maximum = -INFINITY;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int k = row * 256 + lane + i * 32;
    legal[i] = ids[k] >= 0;
    logits[i] = legal[i] ? policy[k] : -INFINITY;
    maximum = fmaxf(maximum, logits[i]);
  }
  for (int delta = 16; delta; delta >>= 1)
    maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, delta));
  maximum = __shfl_sync(0xffffffff, maximum, 0);
  #pragma unroll
  for (int i = 0; i < 8; ++i)
    weights[i] = legal[i] ? __expf(logits[i] - maximum) : 0.f;
  const float total = row_sum(weights);
  #pragma unroll
  for (int i = 0; i < 8; ++i)
    weighted_q[i] = legal[i] ? (weights[i] / total) * q[row * 256 + lane + i * 32] : 0.f;
  const float mean = row_sum(weighted_q);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int k = lane + i * 32;
    output[row * 257 + k] = legal[i] ? logits[i] + beta * (q[row * 256 + k] - mean) : -1e9f;
  }
  if (lane == 0) {
    const float *w = wdl + row * 3;
    float top = fmaxf(w[0], fmaxf(w[1], w[2]));
    float win = __expf(w[0] - top), draw = __expf(w[1] - top), loss = __expf(w[2] - top);
    output[row * 257 + 256] = (win - loss) / ((win + draw) + loss);
  }
}

__global__ void search_q_prior_q(const float *policy, const float *q, const float *wdl,
                                 const int32_t *ids, float *output, float beta) {
  const int row = blockIdx.x, lane = threadIdx.x;
  float logits[8], weights[8], qvals[8], weighted_q[8];
  bool legal[8];
  float maximum = -INFINITY;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int k = row * 256 + lane + i * 32;
    legal[i] = ids[k] >= 0;
    logits[i] = legal[i] ? policy[k] : -INFINITY;
    qvals[i] = legal[i] ? fminf(1.f, fmaxf(-1.f, q[k])) : NAN;
    maximum = fmaxf(maximum, logits[i]);
  }
  for (int delta = 16; delta; delta >>= 1)
    maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, delta));
  maximum = __shfl_sync(0xffffffff, maximum, 0);
  #pragma unroll
  for (int i = 0; i < 8; ++i)
    weights[i] = legal[i] ? __expf(logits[i] - maximum) : 0.f;
  const float total = row_sum(weights);
  #pragma unroll
  for (int i = 0; i < 8; ++i)
    weighted_q[i] = legal[i] ? (weights[i] / total) * qvals[i] : 0.f;
  const float mean = row_sum(weighted_q);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int k = lane + i * 32;
    output[row * 513 + k] = legal[i] ? logits[i] + beta * (qvals[i] - mean) : -1e9f;
    output[row * 513 + 256 + k] = qvals[i];
  }
  if (lane == 0) {
    const float *w = wdl + row * 3;
    float top = fmaxf(w[0], fmaxf(w[1], w[2]));
    float win = __expf(w[0] - top), draw = __expf(w[1] - top), loss = __expf(w[2] - top);
    output[row * 513 + 512] = (win - loss) / ((win + draw) + loss);
  }
}
struct Slot {
  int batch;
  float q_prior_beta;
  bool compact;
  bool return_q;
  int stride;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  // All three inputs are 32-bit words in one pinned transfer. TensorRT
  // receives separate, aligned device addresses inside the same allocation.
  Buffer<int32_t, true> host_input;
  Buffer<int32_t> device_input;
  Buffer<float, true> ho, hr;
  Buffer<float> policy, q, wdl, fused, raw;
  size_t meta_offset() const { return batch * 320; }
  size_t input_words() const { return meta_offset() + batch * 12; }
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  Slot(nvinfer1::ICudaEngine &engine, int n, float beta, bool small, bool with_q)
      : batch(n), q_prior_beta(beta), compact(small), return_q(small && with_q),
        stride(small ? (with_q ? 513 : 257) : 515),
#if NV_TENSORRT_MAJOR > 10 || (NV_TENSORRT_MAJOR == 10 && NV_TENSORRT_MINOR >= 1)
        context(engine.createExecutionContext(nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED)),
#else
        context(engine.createExecutionContext()),
#endif
        host_input(n*332), device_input(n*332), ho(n*stride), hr(small ? 0 : n*515),
        policy(n*256), q(n*256), wdl(n*3), fused(n*stride), raw(small ? 0 : n*515) {
    if(!context) throw std::runtime_error("Cannot create TensorRT context");
    std::fill_n(host_input.ptr,input_words(),0);
    for(auto item : {std::pair<const char *,int>{"tokens",64}, {"meta",12}, {"moves",256}}) {
      nvinfer1::Dims shape; shape.nbDims=2; shape.d[0]=n; shape.d[1]=item.second;
      if(!context->setInputShape(item.first,shape)) throw std::runtime_error("Unsupported input shape");
    }
    for(auto item : {std::pair<const char *,void *>{"tokens",device_input.ptr}, {"meta",device_input.ptr+meta_offset()},
         {"moves",device_input.ptr+n*64}, {"policy",policy.ptr}, {"q",q.ptr}, {"wdl_logits",wdl.ptr}})
      if(!context->setTensorAddress(item.first,item.second)) throw std::runtime_error("Cannot bind engine tensor");
    for(auto item : {std::pair<const char *,int>{"policy",256}, {"q",256}, {"wdl_logits",3}}) {
      auto shape=context->getTensorShape(item.first);
      if(shape.nbDims!=2 || shape.d[0]!=n || shape.d[1]!=item.second ||
         engine.getTensorDataType(item.first)!=nvinfer1::DataType::kFLOAT)
        throw std::runtime_error("Unexpected output shape/type");
    }
  }
  ~Slot() { if(executable) cudaGraphExecDestroy(executable); if(graph) cudaGraphDestroy(graph); }
  void enqueue(cudaStream_t stream) {
    auto *di = device_input.ptr + batch * 64;
    checked(cudaMemcpyAsync(device_input.ptr,host_input.ptr,input_words()*sizeof(int32_t),cudaMemcpyHostToDevice,stream));
    if(!context->enqueueV3(stream)) throw std::runtime_error("TensorRT enqueue failed");
    if(compact && return_q)
      search_q_prior_q<<<batch,32,0,stream>>>(policy.ptr,q.ptr,wdl.ptr,di,fused.ptr,q_prior_beta);
    else if(compact)
      search_q_prior<<<batch,32,0,stream>>>(policy.ptr,q.ptr,wdl.ptr,di,fused.ptr,q_prior_beta);
    else if(q_prior_beta>=0.f)
      q_prior_heads<<<batch,256,0,stream>>>(policy.ptr,q.ptr,wdl.ptr,di,fused.ptr,raw.ptr,q_prior_beta);
    else fuse_heads<<<batch,256,0,stream>>>(policy.ptr,q.ptr,wdl.ptr,di,fused.ptr,raw.ptr);
    checked(cudaGetLastError());
    checked(cudaMemcpyAsync(ho.ptr,fused.ptr,batch*stride*sizeof(float),cudaMemcpyDeviceToHost,stream));
  }
};
} // namespace

namespace nc_native {
struct TrtInference::Impl {
  Logger logger;
  Stream stream;
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<Buffer<uint8_t>> workspace;
  std::vector<std::unique_ptr<Slot>> slots;
  bool compact;
  bool return_q;
  bool graphs;
  int last = 0;
  Impl(const std::string &path, int maximum, bool use_graphs, float beta, bool search, bool with_q)
      : compact(search && beta >= 0.f), return_q(with_q && search && beta >= 0.f), graphs(use_graphs) {
    if(!std::isfinite(beta) || beta < -1.f) throw std::runtime_error("Invalid Q prior beta");
    if(maximum<1 || maximum>64) throw std::runtime_error("Batch must be in 1..64");
    std::ifstream file(path,std::ios::binary);
    if(!file) throw std::runtime_error("Cannot open TensorRT plan");
    std::vector<char> bytes((std::istreambuf_iterator<char>(file)),{});
    initLibNvInferPlugins(&logger,"");
    runtime.reset(nvinfer1::createInferRuntime(logger));
    if(!runtime) throw std::runtime_error("Cannot create TensorRT runtime");
    engine.reset(runtime->deserializeCudaEngine(bytes.data(),bytes.size()));
    if(!engine || engine->getNbIOTensors()!=6) throw std::runtime_error("Cannot load expected six-tensor engine");
    if(engine->getTensorDataType("tokens")!=nvinfer1::DataType::kINT32 ||
       engine->getTensorDataType("moves")!=nvinfer1::DataType::kINT32 ||
       engine->getTensorDataType("meta")!=nvinfer1::DataType::kFLOAT)
      throw std::runtime_error("Unexpected input types");
    for(int n=1;n<=maximum;++n)
      slots.push_back(std::make_unique<Slot>(*engine,n,beta,compact,return_q));
#if NV_TENSORRT_MAJOR > 10 || (NV_TENSORRT_MAJOR == 10 && NV_TENSORRT_MINOR >= 1)
    // Every graph executes on the same stream and finishes before the next call.
    // Tensor addresses stay fixed while all batch sizes share activation memory.
    size_t workspace_bytes = 0;
    for(const auto &slot : slots)
      workspace_bytes = std::max(workspace_bytes, slot->context->updateDeviceMemorySizeForShapes());
    workspace=std::make_unique<Buffer<uint8_t>>(workspace_bytes);
    for(auto &slot : slots) slot->context->setDeviceMemoryV2(workspace->ptr,workspace_bytes);
#endif
    for(auto &slot : slots) {
      for(int k=0;k<3;++k) slot->enqueue(stream);
      checked(cudaStreamSynchronize(stream));
      if(graphs) {
        checked(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        try {
          slot->enqueue(stream);
          checked(cudaStreamEndCapture(stream,&slot->graph));
          checked(cudaGraphInstantiate(&slot->executable,slot->graph,0));
        } catch(...) {
          cudaStreamCaptureStatus state;
          if(cudaStreamIsCapturing(stream,&state)==cudaSuccess && state!=cudaStreamCaptureStatusNone) {
            cudaGraph_t abandoned=nullptr;cudaStreamEndCapture(stream,&abandoned);
            if(abandoned)cudaGraphDestroy(abandoned);
          }
          throw;
        }
      }
    }
  }
  ~Impl() {
    cudaStreamSynchronize(stream);
    slots.clear(); engine.reset(); runtime.reset();
  }
};
TrtInference::TrtInference(const std::string &path,int maximum,bool graphs)
    :TrtInference(path,maximum,graphs,-1.f) {}
TrtInference::TrtInference(const std::string &path,int maximum,bool graphs,float beta)
    :TrtInference(path,maximum,graphs,beta,false) {}
TrtInference::TrtInference(const std::string &path,int maximum,bool graphs,float beta,bool compact,bool with_q)
    :impl(std::make_unique<Impl>(path,maximum,graphs,beta,compact,with_q)) {}
bool TrtInference::compact_output() const { return impl->compact; }
bool TrtInference::has_neural_q() const { return !impl->compact || impl->return_q; }
int TrtInference::output_stride() const { return impl->compact ? (impl->return_q ? 513 : 257) : 515; }
int TrtInference::value_offset() const { return (impl->compact && !impl->return_q) ? 256 : 512; }
TrtInference::~TrtInference()=default;
int TrtInference::maximum_batch() const { return impl->slots.size(); }
const float *TrtInference::evaluate(const uint8_t *t,const float *m,const int16_t *ids,int n) {
  if(n<1 || n>maximum_batch() || !t || !m || !ids) throw std::runtime_error("Invalid inference batch");
  auto &s=*impl->slots[n-1];
  for(int i=0;i<n*64;++i) s.host_input.ptr[i]=t[i];
  for(int i=0;i<n*256;++i) s.host_input.ptr[n*64+i]=ids[i];
  std::memcpy(s.host_input.ptr+s.meta_offset(),m,n*12*sizeof(float));
  if(impl->graphs) checked(cudaGraphLaunch(s.executable,impl->stream));
  else s.enqueue(impl->stream);
  checked(cudaStreamSynchronize(impl->stream)); impl->last=n;
  return s.ho.ptr;
}
const float *TrtInference::raw_output(int n) {
  if(impl->compact) throw std::runtime_error("Raw heads unavailable in search-only mode");
  if(n!=impl->last || n<1) throw std::runtime_error("No matching completed inference");
  auto &s=*impl->slots[n-1];
  checked(cudaMemcpyAsync(s.hr.ptr,s.raw.ptr,n*515*sizeof(float),cudaMemcpyDeviceToHost,impl->stream));
  checked(cudaStreamSynchronize(impl->stream)); return s.hr.ptr;
}
} // namespace nc_native

namespace { thread_local std::string inference_error; }
extern "C" {
void *nci_create(const char *plan,int batch,int graphs) {
  try { return new nc_native::TrtInference(plan,batch,graphs!=0); }
  catch(const std::exception &e) { inference_error=e.what(); return nullptr; }
}
void *nci_create_qprior(const char *plan,int batch,int graphs,float beta) {
  try {
    if(!std::isfinite(beta) || beta<0) throw std::runtime_error("Invalid Q prior beta");
    return new nc_native::TrtInference(plan,batch,graphs!=0,beta);
  } catch(const std::exception &e) {inference_error=e.what();return nullptr;}
}
void nci_destroy(void *handle) { delete static_cast<nc_native::TrtInference *>(handle); }
const char *nci_error() { return inference_error.c_str(); }
int nci_fuse_device(const float *p,const float *q,const float *w,const int32_t *ids,
                   float *out,float *raw,int n,uintptr_t stream) {
  try {
    if(n<1 || !p || !q || !w || !ids || !out || !raw) throw std::runtime_error("Invalid head fusion inputs");
    fuse_heads<<<n,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(p,q,w,ids,out,raw);
    checked(cudaGetLastError());inference_error.clear();return 0;
  } catch(const std::exception &e) {inference_error=e.what();return -1;}
}
int nci_qprior_device(const float *p,const float *q,const float *w,const int32_t *ids,
                     float *out,float *raw,int n,float beta,uintptr_t stream) {
  try {
    if(n<1 || !p || !q || !w || !ids || !out || !raw || !std::isfinite(beta) || beta<0)
      throw std::runtime_error("Invalid Q prior fusion inputs");
    q_prior_heads<<<n,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(p,q,w,ids,out,raw,beta);
    checked(cudaGetLastError());inference_error.clear();return 0;
  } catch(const std::exception &e) {inference_error=e.what();return -1;}
}
int nci_evaluate(void *h,const uint8_t *t,const float *m,const int16_t *ids,int n,float *fused,float *raw) {
  try {
    if(!h || !fused) throw std::runtime_error("Invalid handle/output");
    auto &net=*static_cast<nc_native::TrtInference *>(h);
    std::memcpy(fused,net.evaluate(t,m,ids,n),n*515*sizeof(float));
    if(raw) std::memcpy(raw,net.raw_output(n),n*515*sizeof(float));
    inference_error.clear(); return 0;
  } catch(const std::exception &e) { inference_error=e.what(); return -1; }
}
}
