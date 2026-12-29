#import "avwriter_internal.h"
#import "canvas_internal.h"
#import "media_shared.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

#pragma GCC visibility push(hidden)

static bool pipe_write_all(int fd, const uint8_t *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, buf + off, len - off);
        if (n > 0) {
            off += (size_t)n;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

static void pipe_drain_stderr(int fd, char *out, size_t cap) {
    if (fd < 0 || !out || cap == 0u) return;
    size_t used = 0u;
    char tmp[256];
    for (;;) {
        ssize_t n = read(fd, tmp, sizeof(tmp));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        size_t take = (size_t)n;
        if (take >= cap) {
            memcpy(out, tmp + (take - (cap - 1u)), cap - 1u);
            used = cap - 1u;
            continue;
        }
        if (used + take >= cap) {
            size_t keep = cap - 1u - take;
            memmove(out, out + (used - keep), keep);
            used = keep;
        }
        memcpy(out + used, tmp, take);
        used += take;
    }
    out[used] = '\0';
}

static void pipe_start_stderr_reader(uint64_t handle, int fd) {
    dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0);
    dispatch_queue_t queue = dispatch_queue_create("bloodshot.ffmpeg.stderr", attr);
    pthread_mutex_lock(&bs_cv_mu);
    BsYuvCapture *c = bs_yuv420_slot_locked(handle);
    if (c) {
        c->stderr_group = dispatch_group_create();
        dispatch_group_async(c->stderr_group, queue, ^{
            pipe_drain_stderr(fd, c->stderr_tail, sizeof(c->stderr_tail));
        });
    }
    pthread_mutex_unlock(&bs_cv_mu);
}

BLOODSHOT_EXPORT uint64_t bloodshot_av_yuv_pipe_open(uint32_t w, uint32_t h, const uint8_t *args_ptr, uint64_t args_len) {
    if (!args_ptr || args_len == 0uLL) return 0uLL;
    char *buf = (char *)malloc((size_t)args_len + 1u);
    if (!buf) return 0uLL;
    memcpy(buf, args_ptr, (size_t)args_len);
    buf[args_len] = '\0';
    size_t argc = 0u;
    for (size_t i = 0; i < (size_t)args_len; ++i) {
        if (buf[i] == '\0') argc++;
    }
    if (args_len > 0uLL && buf[args_len - 1u] != '\0') argc++;
    char **argv = (char **)calloc(argc + 2u, sizeof(char *));
    if (!argv) { free(buf); return 0uLL; }
    size_t ai = 0u;
    argv[ai++] = (char *)"ffmpeg";
    size_t pos = 0u;
    while (pos < (size_t)args_len) {
        argv[ai++] = buf + pos;
        while (pos < (size_t)args_len && buf[pos] != '\0') pos++;
        pos++;
    }
    argv[ai] = NULL;

    int in_fds[2] = { -1, -1 };
    int err_fds[2] = { -1, -1 };
    if (pipe(in_fds) != 0) {
        free(argv); free(buf);
        bs_av_set_error("failed creating ffmpeg stdin pipe");
        return 0uLL;
    }
    if (pipe(err_fds) != 0) {
        close(in_fds[0]); close(in_fds[1]);
        free(argv); free(buf);
        bs_av_set_error("failed creating ffmpeg stderr pipe");
        return 0uLL;
    }
    fcntl(in_fds[1], F_SETFD, FD_CLOEXEC);
    fcntl(err_fds[0], F_SETFD, FD_CLOEXEC);
    if (fcntl(in_fds[1], F_SETNOSIGPIPE, 1) != 0) {
        close(in_fds[0]); close(in_fds[1]);
        close(err_fds[0]); close(err_fds[1]);
        free(argv); free(buf);
        bs_av_set_error("failed suppressing SIGPIPE on the ffmpeg stdin pipe");
        return 0uLL;
    }

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, in_fds[0], STDIN_FILENO);
    posix_spawn_file_actions_adddup2(&actions, err_fds[1], STDERR_FILENO);
    posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addclose(&actions, in_fds[0]);
    posix_spawn_file_actions_addclose(&actions, in_fds[1]);
    posix_spawn_file_actions_addclose(&actions, err_fds[0]);
    posix_spawn_file_actions_addclose(&actions, err_fds[1]);

    pid_t pid = 0;
    const int sp = posix_spawnp(&pid, "ffmpeg", &actions, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&actions);
    close(in_fds[0]);
    close(err_fds[1]);
    free(argv);
    free(buf);
    if (sp != 0) {
        close(in_fds[1]);
        close(err_fds[0]);
        bs_av_set_error("failed spawning ffmpeg for async YUV420P pipe");
        return 0uLL;
    }
    uint64_t handle = bs_yuv420_open_internal(w, h, true, pid, in_fds[1], err_fds[0]);
    if (!handle) {
        close(in_fds[1]);
        kill(pid, SIGKILL);
        int st = 0;
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        close(err_fds[0]);
        return 0uLL;
    }
    pipe_start_stderr_reader(handle, err_fds[0]);
    return handle;
}

bool bs_yuv420_pipe_finish(BsYuvCapture *c, bool abort_pipe, dispatch_group_t grp, pid_t pid, int stdin_fd, int stderr_fd) {
    if (abort_pipe && pid > 0) kill(pid, SIGKILL);
    if (grp) dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    if (stdin_fd >= 0) close(stdin_fd);
    if (c->stderr_group) dispatch_group_wait(c->stderr_group, DISPATCH_TIME_FOREVER);
    if (stderr_fd >= 0) close(stderr_fd);
    int status = 0;
    if (pid > 0) {
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    }
    if (abort_pipe) return true;
    if (atomic_load(&c->pipe_failed) || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        if (c->stderr_tail[0] != '\0') {
            char msg[BS_ERR_CAP];
            snprintf(msg, sizeof(msg), "ffmpeg async pipe failed: %s", c->stderr_tail);
            bs_av_set_error(msg);
        } else {
            bs_av_set_error("ffmpeg async pipe exited non-zero");
        }
        return false;
    }
    return true;
}

bool bs_yuv420_commit_async(uint64_t handle) {
    pthread_mutex_lock(&bs_cv_mu);
    BsYuvCapture *c = bs_yuv420_slot_locked(handle);
    if (!c || !c->async_pipe || !c->has_staged || atomic_load(&c->pipe_failed)) {
        pthread_mutex_unlock(&bs_cv_mu);
        bs_av_set_error("invalid or failed async YUV420P pipe handle in commit");
        return false;
    }
    const uint32_t idx = c->staged_idx;
    BsYuvRingSlot *slot = &c->ring[idx];
    const bool captured = slot->captured && c->captured;
    dispatch_semaphore_t gpu_done = slot->gpu_done;
    bool *gpu_failed_ptr = &slot->gpu_failed;
    slot->gpu_done = nil;
    slot->captured = false;
    c->has_staged = false;
    c->captured = false;
    if (!captured) {
        if (c->in_flight_sem) dispatch_semaphore_signal(c->in_flight_sem);
        pthread_mutex_unlock(&bs_cv_mu);
        if (gpu_done) dispatch_semaphore_wait(gpu_done, DISPATCH_TIME_FOREVER);
        bs_av_set_error("GPU canvas did not capture YUV420P frame");
        return false;
    }
    c->committed_frames += 1u;
    const size_t bytes = (size_t)c->width * (size_t)c->height * 3u / 2u;
    id<MTLBuffer> buf = slot->buf;
    int fd = c->stdin_fd;
    dispatch_semaphore_t sem = c->in_flight_sem;
    dispatch_group_t grp = c->pipe_group;
    dispatch_queue_t q = c->pipe_queue;
    dispatch_group_enter(grp);
    dispatch_async(q, ^{
        if (gpu_done) dispatch_semaphore_wait(gpu_done, DISPATCH_TIME_FOREVER);
        if (*gpu_failed_ptr) {
            atomic_store(&c->pipe_failed, true);
        } else if (!atomic_load(&c->pipe_failed)) {
            if (!pipe_write_all(fd, (const uint8_t *)buf.contents, bytes)) {
                atomic_store(&c->pipe_failed, true);
                bs_av_set_error("ffmpeg async pipe write failed");
            } else {
                c->last_slot = idx;
                c->has_last = true;
            }
        }
        if (sem) dispatch_semaphore_signal(sem);
        dispatch_group_leave(grp);
    });
    pthread_mutex_unlock(&bs_cv_mu);
    return true;
}

bool bs_yuv420_repeat_async(uint64_t handle) {
    pthread_mutex_lock(&bs_cv_mu);
    BsYuvCapture *c = bs_yuv420_slot_locked(handle);
    if (!c || !c->async_pipe || c->committed_frames == 0u || atomic_load(&c->pipe_failed)) {
        pthread_mutex_unlock(&bs_cv_mu);
        bs_av_set_error("invalid async YUV420P pipe handle or missing previous frame in repeat_last");
        return false;
    }
    const size_t bytes = (size_t)c->width * (size_t)c->height * 3u / 2u;
    int fd = c->stdin_fd;
    dispatch_group_t grp = c->pipe_group;
    dispatch_queue_t q = c->pipe_queue;
    dispatch_group_enter(grp);
    dispatch_async(q, ^{
        if (!atomic_load(&c->pipe_failed)) {
            if (!c->has_last) {
                atomic_store(&c->pipe_failed, true);
                bs_av_set_error("missing previous YUV420P frame in repeat_last");
            } else {
                id<MTLBuffer> buf = c->ring[c->last_slot].buf;
                if (!pipe_write_all(fd, (const uint8_t *)buf.contents, bytes)) {
                    atomic_store(&c->pipe_failed, true);
                    bs_av_set_error("ffmpeg async pipe write failed (repeat_last)");
                }
            }
        }
        dispatch_group_leave(grp);
    });
    pthread_mutex_unlock(&bs_cv_mu);
    return true;
}

bool bs_yuv420_write_bgra_async(uint64_t handle, const uint8_t *bgra, uint64_t bgra_len) {
    if (!bgra) return false;
    pthread_mutex_lock(&bs_cv_mu);
    BsYuvCapture *c = bs_yuv420_slot_locked(handle);
    if (!c || !c->async_pipe || atomic_load(&c->pipe_failed)) {
        pthread_mutex_unlock(&bs_cv_mu);
        bs_av_set_error("invalid async YUV420P pipe handle in write_frame");
        return false;
    }
    const uint32_t w = c->width, h = c->height;
    const size_t bgra_need = (size_t)w * (size_t)h * 4u;
    const size_t yuv_bytes = (size_t)w * (size_t)h * 3u / 2u;
    if (bgra_len < bgra_need) {
        pthread_mutex_unlock(&bs_cv_mu);
        bs_av_set_error("BGRA frame slice too small for async YUV420P pipe");
        return false;
    }
    dispatch_semaphore_t sem = c->in_flight_sem;
    if (sem) {
        pthread_mutex_unlock(&bs_cv_mu);
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        pthread_mutex_lock(&bs_cv_mu);
    }
    c = bs_yuv420_slot_locked(handle);
    if (!c || atomic_load(&c->pipe_failed)) {
        if (sem) dispatch_semaphore_signal(sem);
        pthread_mutex_unlock(&bs_cv_mu);
        return false;
    }
    const uint32_t idx = c->stage_slot;
    c->stage_slot = (idx + 1u) % BS_YUV_RING_SLOTS;
    const uint32_t fix = c->frame_ix++;
    id<MTLBuffer> buf = c->ring[idx].buf;
    int fd = c->stdin_fd;
    dispatch_group_t grp = c->pipe_group;
    dispatch_queue_t q = c->pipe_queue;
    c->committed_frames += 1u;
    pthread_mutex_unlock(&bs_cv_mu);

    bs_yuv420_bgra_to_yuv420p_cpu(bgra, (uint8_t *)buf.contents, w, h, fix);
    dispatch_group_enter(grp);
    dispatch_async(q, ^{
        if (!atomic_load(&c->pipe_failed)) {
            if (!pipe_write_all(fd, (const uint8_t *)buf.contents, yuv_bytes)) {
                atomic_store(&c->pipe_failed, true);
                bs_av_set_error("ffmpeg async pipe write failed");
            } else {
                c->last_slot = idx;
                c->has_last = true;
            }
        }
        if (sem) dispatch_semaphore_signal(sem);
        dispatch_group_leave(grp);
    });
    return true;
}

#pragma GCC visibility pop
