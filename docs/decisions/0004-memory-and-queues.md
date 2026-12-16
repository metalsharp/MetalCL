# 4. Memory and queues

**Memory is shared.** Apple silicon has one memory, so buffers use shared storage. Mapping a buffer returns its address. A read or a write is a copy by the CPU when nothing is ahead of it in the queue, and goes through a staging buffer in GPU order otherwise.

**`CL_MEM_USE_HOST_PTR` wraps the program's memory** when the pages around it can be mapped. Otherwise the contents are copied when the buffer is mapped and unmapped, as the specification allows.

**Commands are batched.** A queue keeps a command buffer open and adds to it. It is committed at a flush, a wait, or 64 commands. A shared event per queue tells when one is done.

**We order commands ourselves.** Resources are untracked, because Metal cannot see what a kernel reaches through a pointer. A fence chains the encoders, and a memory barrier separates dispatches. In an out-of-order queue, dispatches without a dependency run together.

**One lock** guards queues and events. Compilation and the program's callbacks run outside it.
