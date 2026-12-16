# 3. Handles are pointers to objects, in every kind of program

A handle points to the object, whose first word points to a table of functions. ICD loaders require that.

In Wine, the loader is a Windows program, so the table must hold Windows functions. The Wine module gives its own table to the library (`mcl_set_client`), which puts it in every object. No wrapper objects are needed.

In a 32-bit Windows program a handle has four bytes. The library allocates such a program's objects below 4 GB, through an allocator that the Wine module provides. The low four bytes of the first word are the table's address, so the same object serves both sides and there is no table of handles to keep.

The 32-bit side of `metalcl.dll` widens arrays of handles, sizes and pointers before the call and narrows results after it. All parameters travel as 64-bit values, so one unix-side function serves all programs.
