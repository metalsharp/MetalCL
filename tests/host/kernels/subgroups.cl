#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
kernel void subgroups(global int *a, global atomic_int *n, global uint *d) {
  size_t i = get_global_id(0);
  a[i] = sub_group_reduce_add(a[i]) + sub_group_scan_exclusive_max(a[i]) + sub_group_shuffle(a[i], get_sub_group_local_id() ^ 1);
  sub_group_barrier(CLK_GLOBAL_MEM_FENCE);
  atomic_fetch_add_explicit(n, a[i], memory_order_relaxed, memory_scope_device);
  d[i] = dot(as_uchar4(d[i]), as_uchar4(a[i]));
}
