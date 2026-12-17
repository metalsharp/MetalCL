# 4. Memory and queues

**Memory is shared.** Apple silicon has one memory, so buffers use shared storage. Mapping a buffer returns its address. A read or a write is a copy by the CPU when nothing is ahead of it in the queue, and goes through a staging buffer in GPU order otherwise.

**`CL_MEM_USE_HOST_PTR` wraps the program's memory** when the pages around it can be mapped. Otherwise the contents are copied when the buffer is mapped and unmapped, as the specification allows.

**Commands are batched.** A queue keeps a command buffer open and adds to it. It is committed at a flush, a wait, or 64 commands. Metal's completion handler tells when one is done.

**Queues wait for each other through shared events, and only then signal them.** A signal from the GPU at the end of a batch makes a wait for that batch longer: by 90 µs in Houdini's shallow water, which waits 3,700 times. Most programs have one queue, or queues that never wait for each other. So batches signal only after a queue of their context has waited for another. If the batch it waits for went out without a signal, the host signals a second event when the batch completes.

**We order commands ourselves.** Resources are untracked, because Metal cannot see what a kernel reaches through a pointer. A fence chains the encoders, and a memory barrier separates dispatches. In an out-of-order queue, dispatches without a dependency run together.

**One lock** guards queues and events. Compilation and the program's callbacks run outside it.
