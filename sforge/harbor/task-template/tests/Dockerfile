# Reviewer builds finish before any private inputs are consumed.
ARG INFRATHON_JUDGE_PUBLIC_IMAGE=judge-public
ARG INFRATHON_REVIEWER_IMAGE=reviewer-source
@judge_arg@FROM @judge_image@ AS judge-public
USER root
COPY licenses/ /usr/share/doc/infrathon/licenses/

# ── Reviewer ──────────────────────────────────────────────────────────────
# Agent CLI for the reviewer, in the layout SForge mounts at /opt/agent-runtime.
# REVIEW_AGENT=none skips it (API engine, or review switched off).
FROM node:22-bookworm-slim@sha256:bb1bfa8eeb0ecbb463fc52f1b689d147b73f53cc57ab6cf0d22eb27504e27070 AS agent-runtime
ARG REVIEW_AGENT=codex
ARG REVIEW_MODE=enforce
ARG REVIEW_ENGINE=agent
ARG REVIEW_AGENT_RUNTIME=
ARG REVIEW_AGENT_VERSION=
COPY _infrathon/review/build_agent_runtime.sh /tmp/build_agent_runtime.sh
RUN sh /tmp/build_agent_runtime.sh "${REVIEW_AGENT}" "${REVIEW_AGENT_VERSION}" /opt/agent-runtime

FROM judge-public AS reviewer-source
# The two libraries the vendored review code imports, kept out of the task's
# own Python environment.
@review_libraries@COPY --from=agent-runtime /opt/agent-runtime /opt/agent-runtime
# The agent's starting files, by their Work-image path: the baseline every
# submission is compared with, and the briefs the agent was given.
COPY --from=work @cwd@ \
     /opt/infrathon/review/baseline@cwd@
@review_briefs@COPY _infrathon/infrathon_runtime /opt/infrathon/runtime/infrathon_runtime
COPY _infrathon/review/sforge /opt/infrathon/review/lib/sforge
COPY _infrathon/review/UPSTREAM.json /opt/infrathon/review/UPSTREAM.json
COPY @scope@/llm_judge/task.json /opt/infrathon/review/task/task.json
COPY @scope@/llm_judge/POLICY.md /opt/infrathon/review/task/llm_judge/POLICY.md
# The egress proxy runs as an unprivileged account in its own container.
COPY _infrathon/review/egress_launcher.py _infrathon/review/web_proxy.py \
     _infrathon/review/sforge/harness/llm_judge/egress_proxy.py /opt/infrathon-egress/
RUN chown -R root:root /opt/infrathon /opt/infrathon-egress /opt/agent-runtime \
    && chmod -R go-rwx /opt/infrathon \
    && chmod -R a+rX,go-w /opt/infrathon-egress /opt/agent-runtime \
    && mkdir -p /infrathon/review-in /infrathon/review-out /infrathon/egress-plan \
       /var/lib/infrathon /run/infrathon/review \
    && chmod 0700 /infrathon /var/lib/infrathon /run/infrathon \
    && chmod 0755 /infrathon/egress-plan
# No GPU: neither the review nor the proxy may touch a card.
ENV NVIDIA_VISIBLE_DEVICES=void \
    CUDA_VISIBLE_DEVICES=
WORKDIR /
USER root
ENTRYPOINT []

# The proxy and reviewer use the same image. Neither stage receives private.
FROM ${INFRATHON_REVIEWER_IMAGE} AS reviewer

# ── Judge ─────────────────────────────────────────────────────────────────
FROM ${INFRATHON_JUDGE_PUBLIC_IMAGE} AS @judge_stage@

USER root
@private_layer@
# Infrathon-on-Harbor runtime (sforge/harbor/runtime).  Root-only:
# candidate code runs as `agent` and has no reason to read any of it.
COPY _infrathon/infrathon_runtime /opt/infrathon/runtime/infrathon_runtime
COPY @scope@/infrathon.json /opt/infrathon/task.json
COPY test.sh /tests/test.sh
RUN chown -R root:root /opt/infrathon /tests \
    && chmod -R go-rwx /opt/infrathon /tests \
    && chmod 0700 /tests/test.sh \
    && mkdir -p /infrathon/inbox /infrathon/outbox /infrathon/review-in /infrathon/review-out \
       /var/lib/infrathon /run/infrathon \
    && chmod 0700 /infrathon \
    && chmod 0755 /infrathon/outbox \
    && chmod 1777 /infrathon/inbox \
    && chmod 0700 /var/lib/infrathon /run/infrathon

WORKDIR @judge_workdir@
USER root
ENTRYPOINT []
@last_stage@