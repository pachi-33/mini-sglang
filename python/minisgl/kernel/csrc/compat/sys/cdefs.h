/* Compatibility wrapper for sys/cdefs.h
 * Workaround for CUDA 12.8 + glibc 2.38+ noexcept conflict in C++20 mode.
 *
 * This wrapper includes the original sys/cdefs.h and then redefines __THROW
 * to be empty, preventing noexcept from being added to function declarations.
 * This resolves the conflict between CUDA's math_functions.h and glibc's
 * mathcalls.h in C++20 mode where noexcept is part of the type system.
 */

/* Include the original header first to get all other definitions */
#include_next <sys/cdefs.h>

/* Redefine __THROW to be empty to avoid noexcept conflicts */
#undef __THROW
#define __THROW

#undef __THROWNL
#define __THROWNL

#undef __NTH
#define __NTH(fct) fct

#undef __NTHNL
#define __NTHNL(fct) fct
