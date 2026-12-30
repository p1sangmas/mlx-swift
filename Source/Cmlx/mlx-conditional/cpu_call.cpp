#include "cpu_call.h"

#include "mlx/allocator.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/c/error.h"
#include "mlx/c/private/mlx.h"
#include "mlx/primitives.h"

using namespace mlx::core;

namespace {

using Fun = void (*)(const void*, void*, size_t, void*);

class CPUCall : public Primitive {
 public:
  CPUCall(Stream stream, Fun fun, std::shared_ptr<void> payload)
      : Primitive(stream), fun_(fun), payload_(std::move(payload)) {}

  void eval_cpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& in = inputs[0];
    auto& out = outputs[0];
    if (!in.flags().row_contiguous) {
      throw std::invalid_argument("[cpu_call] The input is not contiguous.");
    }
    out.set_data(allocator::malloc(out.nbytes()));
    // Holding the data keeps both buffers alive until the call is over, even if nobody wants the result any more.
    cpu::get_command_encoder(stream()).dispatch(
        [fun = fun_,
         payload = payload_,
         from = in.data<char>(),
         to = out.data<char>(),
         bytes = in.nbytes(),
         held = std::pair(in.data_shared_ptr(), out.data_shared_ptr())]() {
          fun(from, to, bytes, payload.get());
        });
  }

  void eval_gpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("[cpu_call] Needs a CPU stream.");
  }

  DEFINE_NAME(CPUCall)

 private:
  Fun fun_;
  std::shared_ptr<void> payload_;
};

} // namespace

extern "C" int mlx_cpu_call(
    mlx_array* res,
    const mlx_array input,
    Fun fun,
    void* payload,
    void (*dtor)(void*),
    const mlx_stream s) {
  try {
    std::shared_ptr<void> held(payload, dtor);
    auto& in = mlx_array_get_(input);
    mlx_array_set_(
        *res,
        array(
            in.shape(),
            in.dtype(),
            std::make_shared<CPUCall>(mlx_stream_get_(s), fun, std::move(held)),
            {in}));
  } catch (std::exception& e) {
    mlx_error(e.what());
    return 1;
  }
  return 0;
}
