#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FA_DECODE_PLANNER_DMA_BRIDGE_CAPSULE "dconstrain._core.planner_dma_boolean_bridge.v13"
#define FA_DECODE_PLANNER_DMA_BRIDGE_ABI 13U

// Current-BLOCK semantic preparation, filled in the CPU warm worker and
// transferred with the existing slab. No sample-dependent persistent assets.
typedef struct FaDecodeSemanticPreparationV1 {
  // Native columns: cores Kx6 i64, offsets G+1 u32, events Ex2 i64, depths E i64.
  // Core row: first cell, cell count, first public group, group count,
  // occurrence base, choice count. No per-group copies of core metadata/counts.
  uint64_t columns[4];
  uint64_t core_ranges_offset;      // aliases columns[0], stride 6 (not another allocation)
  uint64_t edge_predicates_offset;  // public group -> complete SCHEMA predicate
  uint32_t groups, events, cores, max_events, max_core_groups;
} FaDecodeSemanticPreparationV1;

// One exact affine segment of the ordered valid applications. Duplicate
// edges keep distinct groups; no probability paths are merged.
typedef struct FaDecodeApplicationRangeV1 {
  uint32_t first, count, source, target, group;
} FaDecodeApplicationRangeV1;

typedef struct FaDecodePlannerDeviceViewV1 {
  uint64_t device_address;
  uint64_t pinned_viability_address;
  uint64_t logical_bytes;
  uint64_t input_bytes;
  uint64_t packed_rows_offset;
  uint64_t token_ids_offset;
  uint64_t token_class_ids_offset;
  uint64_t application_sources_offset;
  uint64_t application_targets_offset;
  uint64_t application_groups_offset;
  uint64_t terminal_offset;
  uint64_t viability_target_offset;
  uint64_t viability_source_offset;
  uint64_t group_support_offset;
  uint32_t packed_row_byte_count;
  uint32_t packed_class_count;
  uint32_t token_id_count;
  uint32_t application_count;
  uint32_t cell_count;
  uint32_t group_support_count;
  uint32_t group_count;
  uint32_t horizon;
  uint32_t start_cell;
  uint64_t sampling_group_offsets;
  uint64_t sampling_group_labels_offset;
  uint64_t sampling_global_labels_offset;
  uint64_t sampling_group_origins_offset;
  uint32_t sampling_public_group_count;
  uint32_t sampling_edge_label_count;
  uint32_t sampling_label_count;
  uint64_t group_predicate_ids_offset;
  uint32_t predicate_count;
  uint32_t sampling_index_bytes;
  uint64_t application_ranges_offset;
  uint32_t application_range_count;
  FaDecodeSemanticPreparationV1 semantic;
} FaDecodePlannerDeviceViewV1;

typedef int (*FaDecodePlannerBindApplicationsV1)(const FaDecodePlannerDeviceViewV1*, uintptr_t);

// Borrowed immutable SCHEMA columns, valid under the bridge's active native
// consumption lease. A sampling schema GPU owner copies them once at setup;
// it must not retain a request's bridge or dynamic ticket data across samples.
// Width/order: ordinary u32, members u32, exclusions u32, specials u32,
// member_offsets i64, label_membership i64, exclusion_offsets i64, label_exclusion i64.
typedef struct FaDecodePlannerSamplingSchemaV1 {
  uint64_t identity;
  uint64_t addresses[8];
  uint64_t counts[8];
  uint64_t exclusion_identity;  // monotonic immutable SERVICE allocation ID, never an address
} FaDecodePlannerSamplingSchemaV1;

// Borrowed CPU-only immutable schema + live BLOCK projection inputs. Valid
// only within the current exact ticket's native consumption lease. No Python
// topology/result materialization and no additional H2D slab fields.
// Schema i64 columns: default labels; override/default term globals; term row;
// row membership; membership offsets/tokens; per-core choice counts; per-edge
// event offsets; local choice/alternative/depth/alternative-count; stable
// membership-row order. All order
// is authoritative, including duplicate membership and occurrence semantics.
#define FA_DECODE_WEIGHTED_SCHEMA_COLUMNS 14U
typedef struct FaDecodePlannerWeightedMetadataV1 {
  uint64_t schema_identity;
  uint64_t addresses[FA_DECODE_WEIGHTED_SCHEMA_COLUMNS];
  uint64_t counts[FA_DECODE_WEIGHTED_SCHEMA_COLUMNS];
  const int64_t* active_labels;
  const int32_t* label_to_compact;
  const uint64_t* label_stamps;
  uint64_t label_epoch;
  const int64_t* core_offsets;
  const uint32_t* active_cores;
  const uint32_t* edge_offsets;
  const uint32_t* ordinary_tokens;
  const uint32_t* special_tokens;
  uint64_t label_count, ordinary_label_count, special_count, ordinary_count;
  uint64_t core_count, active_core_count, edge_count, public_group_count;
  uint64_t cells, start, horizon;
  // Complete SCHEMA edge predicates, not the productive BLOCK subset. Null
  // when this ticket does not use the schema-wide packed support namespace.
  const uint32_t* edge_predicate_ids;
} FaDecodePlannerWeightedMetadataV1;

typedef struct FaDecodePlannerDmaBridgeV1 {
  uint32_t abi_version;
  void* context;
  int (*wait_on_stream)(
      void* context,
      uintptr_t stream,
      FaDecodePlannerDeviceViewV1* view,
      FaDecodePlannerBindApplicationsV1 bind_applications
  );
  int (*record_consumption)(void* context, uintptr_t stream);
  int (*abort_consumption)(void* context, uintptr_t stream);
  int (*sampling_schema)(void* context, FaDecodePlannerSamplingSchemaV1* schema);
  int (*weighted_metadata)(void* context, FaDecodePlannerWeightedMetadataV1* metadata);
} FaDecodePlannerDmaBridgeV1;

#ifdef __cplusplus
}
#endif
