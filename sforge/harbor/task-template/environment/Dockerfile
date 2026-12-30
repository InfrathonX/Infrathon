# Extend the released, public-only Work image.
ARG INFRATHON_WORK_IMAGE=work-source
@first_stage@FROM @work_image@ AS work-source
USER root
COPY licenses/ /usr/share/doc/infrathon/licenses/
RUN rm -f /etc/sudoers.d/mlsysforge-agent && mkdir -p /solution && chmod 0755 /solution
@task_files@
# Conda Python in this image lacks pidfd bindings. Build the small shim with
# this image's kernel headers. No additional packages or capabilities needed.
COPY _infrathon/sforge-submit /usr/local/bin/sforge-submit
COPY _infrathon/work_guard.py _infrathon/pidfd.c /opt/infrathon/
COPY @scope@/client.json /opt/infrathon/client.json
RUN (python3 -c 'import os,signal; os.pidfd_open; signal.pidfd_send_signal' || cc -O2 -Wall -Werror -fPIC -shared /opt/infrathon/pidfd.c -o /opt/infrathon/pidfd.so) \
    && rm /opt/infrathon/pidfd.c \
    && chown -R root:root /usr/local/bin/sforge-submit /opt/infrathon \
    && chmod 0755 /usr/local/bin/sforge-submit /opt/infrathon \
    && chmod 0644 /opt/infrathon/client.json \
    && mkdir -p /infrathon/inbox /infrathon/outbox \
    && chmod 1777 /infrathon/inbox && chmod 0755 /infrathon /infrathon/outbox

USER agent
WORKDIR @cwd@
ENTRYPOINT []
CMD ["bash"]

# BuildKit skips work-source when a compatible prebuilt Work image is selected.
FROM ${INFRATHON_WORK_IMAGE} AS work
