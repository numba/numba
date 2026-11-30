Fix ``np.sign`` for large unsigned integers
-------------------------------------------

``np.sign`` on unsigned integers with the high bit set now returns ``1``,
matching NumPy, instead of the type's maximum value.
