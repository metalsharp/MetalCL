// Work-item functions, from Metal's thread positions and the root constant buffer.
#include "mcl.h"

#define R __mcl_root()
#define DIM(d, v, out) ((d) < 3 ? (size_t)(v)[d] : (size_t)(out))

CONSTFN uint get_work_dim(void) { return R->work_dim; }
CONSTFN size_t get_global_size(uint d) { return d < 3 ? R->global_size[d] : 1; }
CONSTFN size_t get_global_offset(uint d) { return d < 3 ? R->global_offset[d] : 0; }
CONSTFN size_t get_global_id(uint d) {
  return d < 3 ? (size_t)__mcl_global_pos()[d] + R->global_offset[d] : 0;
}
CONSTFN size_t get_local_size(uint d) { return DIM(d, __mcl_local_size(), 1); }
CONSTFN size_t get_enqueued_local_size(uint d) { return d < 3 ? R->enqueued_local_size[d] : 1; }
CONSTFN size_t get_local_id(uint d) { return DIM(d, __mcl_local_pos(), 0); }
CONSTFN size_t get_num_groups(uint d) { return d < 3 ? R->num_groups[d] : 1; }
CONSTFN size_t get_group_id(uint d) {
  return d < 3 ? (size_t)(__mcl_group_pos()[d] + R->group_base[d]) : 0;
}
CONSTFN size_t get_global_linear_id(void) {
  uint3 p = __mcl_global_pos();
  return ((size_t)p.z * R->global_size[1] + p.y) * R->global_size[0] + p.x;
}
CONSTFN size_t get_local_linear_id(void) {
  uint3 p = __mcl_local_pos(), s = __mcl_local_size();
  return (p.z * s.y + p.y) * s.x + p.x;
}

// What libclc's own sources call.
#define CLC(name) \
  CONSTFN size_t __clc_##name(uint d) { return name(d); }
CLC(get_global_id) CLC(get_local_id) CLC(get_group_id) CLC(get_global_size) CLC(get_local_size)
CLC(get_num_groups) CLC(get_global_offset) CLC(get_enqueued_local_size)
CONSTFN uint __clc_get_work_dim(void) { return get_work_dim(); }
