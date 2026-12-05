#pragma once
#include <cstdint>

namespace MegaMoeTrainW8A8 {
// Frozen W8A8 saved-state and UB contract. No BF16 operator dependency.
constexpr uint32_t kSaveNone = 1, kSaveMxFp8 = 3;
constexpr uint32_t BACKWARD_DP_PARTIAL_TILE_N = 256U;
constexpr uint32_t SWIGLU_N_HALF = 2U;
constexpr float kMegaMoeSwigluLimitDisabled = 3.402823466e+38F;
constexpr uint32_t kBf16Bytes = 2;
template <uint32_t RawRows, uint32_t ChunkRows = RawRows, uint32_t ChunkColumns = 256>
struct SavedGateUpQuantUbLayoutFor {
    static constexpr uint32_t kRows = ChunkRows;
    static constexpr uint32_t kColumns = ChunkColumns;
    static constexpr uint32_t kElements = kRows * kColumns;
    static constexpr uint32_t kGroups = kElements / 32;
    // Both source planes reserve the original 256-feature pitch.
    static constexpr uint32_t gateData = 2 * RawRows * 256 * kBf16Bytes;
    static constexpr uint32_t upData = gateData + kElements;
    static constexpr uint32_t compactScale = upData + kElements;
    static constexpr uint32_t gateScale = compactScale + kGroups * 2;
    static constexpr uint32_t upScale = gateScale + kRows * 32;
    static constexpr uint32_t maxExp = upScale + kRows * 32;
    static constexpr uint32_t halfScale = maxExp + kGroups * 2;
    static constexpr uint32_t totalBytes = halfScale + kGroups * 2;
    static constexpr uint32_t maskPlaneBytes = kRows * 32;
    static constexpr uint32_t gateHigh = totalBytes;
    static constexpr uint32_t upLow = gateHigh + maskPlaneBytes;
    static constexpr uint32_t upHigh = upLow + maskPlaneBytes;
    static constexpr uint32_t totalBytesWithClipMasks = upHigh + maskPlaneBytes;
};

using SavedGateUpQuantUbLayout = SavedGateUpQuantUbLayoutFor<128>;

template <uint32_t Rows, uint32_t Columns, uint32_t ScratchOffset>
struct SinglePlaneQuantUbLayout {
    static constexpr uint32_t kRows = Rows, kColumns = Columns;
    static constexpr uint32_t kElements = kRows * kColumns;
    static constexpr uint32_t kGroups = kElements / 32;
    static constexpr uint32_t gateData = ScratchOffset;
    static constexpr uint32_t gateScale = gateData + kElements;
    static constexpr uint32_t compactScale = gateScale + kRows * 32;
    static constexpr uint32_t maxExp = compactScale + kGroups * 2;
    static constexpr uint32_t halfScale = maxExp + kGroups * 2;
    static constexpr uint32_t totalBytes = halfScale + kGroups * 2;
    // The single-plane quantizer cannot call Save, so these paired views
    // reserve no additional storage.
    static constexpr uint32_t upData = gateData, upScale = gateScale;
    static constexpr uint32_t maskPlaneBytes = kRows * 32;
    static constexpr uint32_t gateHigh = gateScale, upLow = gateScale, upHigh = gateScale;
};

// Hp occupies the third 64 KiB UB tile. The fused gradient path also keeps
// dUp in the second tile, so it transposes Hp above all three work tiles.
template <uint32_t TransposeOffset = 65536>
struct HpTokenQuantUbLayoutFor {
    static constexpr uint32_t transpose = TransposeOffset;
    static constexpr uint32_t kRows = 128, kColumns = 64;
    static constexpr uint32_t kElements = kRows * kColumns;
    static constexpr uint32_t kGroups = kElements / 32;
    static constexpr uint32_t gateData = transpose + kElements * 2;
    static constexpr uint32_t upData = gateData + kElements;
    static constexpr uint32_t compactScale = upData + kElements;
    static constexpr uint32_t gateScale = compactScale + kGroups * 2;
    static constexpr uint32_t upScale = gateScale + kRows * 32;
    static constexpr uint32_t maxExp = upScale + kRows * 32;
    static constexpr uint32_t halfScale = maxExp + kGroups * 2;
    static constexpr uint32_t totalBytes = halfScale + kGroups * 2;
    static constexpr uint32_t maskPlaneBytes = kRows * 32;
    static constexpr uint32_t gateHigh = totalBytes;
    static constexpr uint32_t upLow = gateHigh + maskPlaneBytes;
    static constexpr uint32_t upHigh = upLow + maskPlaneBytes;
    static constexpr uint32_t totalBytesWithClipMasks = upHigh + maskPlaneBytes;
};
using HpTokenQuantUbLayout = HpTokenQuantUbLayoutFor<>;
static_assert(HpTokenQuantUbLayout::totalBytesWithClipMasks <= 131072,
              "Hp transpose/quant scratch must not overwrite live dHp or Hp");
using HpTokenQuantPreserveGradUbLayout = HpTokenQuantUbLayoutFor<196608>;

}  // namespace MegaMoeTrainW8A8
