#include <gtest/gtest.h>
#include <xgrammar/xgrammar.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace xgrammar {
namespace {

DLTensor MakeTensor(void* data, DLDataType dtype, int ndim, int64_t* shape) {
  DLTensor tensor{};
  tensor.data = data;
  tensor.device = DLDevice{kDLCPU, 0};
  tensor.ndim = ndim;
  tensor.dtype = dtype;
  tensor.shape = shape;
  tensor.strides = nullptr;  // DLPack: NULL strides means compact row-major
  return tensor;
}

// Each row of the bitmask allows a different single token, so a wrong row stride shows up as a
// wrong row being masked.
TEST(XGrammarApplyTokenBitmaskTest, NullStrides) {
  const int vocab_size = 40;
  const int batch_size = 3;
  const int32_t bitmask_size = GetBitmaskSize(vocab_size);
  std::vector<int32_t> bitmask(batch_size * bitmask_size, 0);
  for (int row = 0; row < batch_size; ++row) {
    int token = row * 17;
    bitmask[row * bitmask_size + token / 32] = 1 << (token % 32);
  }
  int64_t bitmask_shape[2] = {batch_size, bitmask_size};
  DLTensor bitmask_tensor =
      MakeTensor(bitmask.data(), GetBitmaskDLType(), /*ndim=*/2, bitmask_shape);

  std::vector<float> logits(batch_size * vocab_size, 1.0f);
  int64_t logits_shape[2] = {batch_size, vocab_size};
  DLTensor logits_tensor =
      MakeTensor(logits.data(), DLDataType{kDLFloat, 32, 1}, /*ndim=*/2, logits_shape);

  ApplyTokenBitmaskInplaceCPU(&logits_tensor, bitmask_tensor, vocab_size);

  for (int row = 0; row < batch_size; ++row) {
    for (int token = 0; token < vocab_size; ++token) {
      float value = logits[row * vocab_size + token];
      if (token == row * 17) {
        EXPECT_EQ(value, 1.0f) << "row " << row << " token " << token;
      } else {
        EXPECT_TRUE(std::isinf(value) && value < 0) << "row " << row << " token " << token;
      }
    }
  }
}

TEST(XGrammarApplyTokenBitmaskTest, NullStrides1D16Bits) {
  const int vocab_size = 40;
  std::vector<int32_t> bitmask(GetBitmaskSize(vocab_size), 0);
  bitmask[0] = 1 << 5;
  int64_t bitmask_shape[1] = {static_cast<int64_t>(bitmask.size())};
  DLTensor bitmask_tensor =
      MakeTensor(bitmask.data(), GetBitmaskDLType(), /*ndim=*/1, bitmask_shape);

  const uint16_t kOneFp16 = 0x3c00, kMinusInfinityFp16 = 0xfc00;
  std::vector<uint16_t> logits(vocab_size, kOneFp16);
  int64_t logits_shape[1] = {vocab_size};
  DLTensor logits_tensor =
      MakeTensor(logits.data(), DLDataType{kDLFloat, 16, 1}, /*ndim=*/1, logits_shape);

  ApplyTokenBitmaskInplaceCPU(&logits_tensor, bitmask_tensor, vocab_size);

  for (int token = 0; token < vocab_size; ++token) {
    EXPECT_EQ(logits[token], token == 5 ? kOneFp16 : kMinusInfinityFp16) << "token " << token;
  }
}

}  // namespace
}  // namespace xgrammar
