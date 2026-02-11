/* The core implementation of Neumann WoB for velocity-based fluids. */
#pragma once

#include "fluids_common.cuh"

// Number of parallel sample lanes for VPL gather.
// Each evaluation point is processed by NUM_SAMPLE_LANES threads in the Y dimension.
#define NUM_SAMPLE_LANES 8

// Atomic add for owl vector types (CUDA only provides scalar atomicAdd).
template <int Dim>
inline __device__ void atomicAddVec(owl::vec_t<float, Dim> *addr, const owl::vec_t<float, Dim> &val) {
    atomicAdd(&(addr->x), val.x);
    atomicAdd(&(addr->y), val.y);
    if constexpr (Dim == 3) atomicAdd(&(addr->z), val.z);
}

template <int Dim> struct ProjectionVPLRecord {
    owl::vec_t<float, Dim> position;
    float value;
};

template <int Dim> struct ProjectionRayGenData {
    OptixTraversableHandle acc_structure;
    Mesh mesh;
    Mesh pseudo_boundary_mesh;
    DeviceConfig<Dim> config;
    int device_index;
    int device_count;
    float dt;

    owl::vec_t<float, Dim> *evaluation_point_buf;
    float *winding_number_buf;
    owl::vec_t<float, Dim> *new_velocity_buf;
    utils::randState_t *random_state_buf;
    int num_evaluation_points;

    float *grid_winding_number_buf;
    owl::vec_t<float, Dim> *grid_velocity_buf;
    owl::vec_t<float, Dim> *grid_advection_velocity_buf;
    owl::vec_t<float, Dim> solid_velocity;
    owl::vec_t<float, Dim + 1> *velocity_source_buf;
    int velocity_source_count;
    ProjectionVPLRecord<Dim> *vpl_data_buf;
};
