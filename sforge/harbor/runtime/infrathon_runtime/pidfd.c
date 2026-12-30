/* Some Conda Python builds omit the pidfd functions even on recent Linux.
 * Use the target image's kernel headers, keeping PID reuse protection.
 * See https://man7.org/linux/man-pages/man2/pidfd_open.2.html and
 * https://man7.org/linux/man-pages/man2/pidfd_send_signal.2.html.
 */
#define _GNU_SOURCE
#include <sys/syscall.h>
#include <unistd.h>

int work_pidfd_open(int pid) {
    return (int)syscall(SYS_pidfd_open, pid, 0U);
}

int work_pidfd_signal(int fd, int sig) {
    return (int)syscall(SYS_pidfd_send_signal, fd, sig, NULL, 0U);
}
