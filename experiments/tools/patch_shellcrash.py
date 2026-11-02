#!/usr/bin/env python3
"""Patch ShellCrash clash_modify.sh so routing-mark can be disabled.

ShellCrash hardcodes `routing-mark: $routing_mark` into the generated
config. That mark only works when the kernel has a matching
`ip rule add fwmark ... table N` policy route, which requires root.
On a non-root headless server this makes every proxied connection fail
with "dns resolve failed". This patch adds a `no_routing_mark=ON` switch
in ShellCrash.cfg that omits the routing-mark line entirely.
"""
import io
import sys

PATH = "/home/zeyang/.local/share/ShellCrash/starts/clash_modify.sh"

with io.open(PATH, encoding="utf-8") as f:
    s = f.read()

if "no_routing_mark" in s:
    print("already patched")
    sys.exit(0)

anchor = "log-level: info\nipv6: true\n"
if anchor not in s:
    print("ANCHOR_NOT_FOUND")
    sys.exit(1)
s = s.replace(anchor, anchor, 1)

# the switch must be evaluated OUTSIDE the heredoc, otherwise the if/fi
# block would be emitted literally into the generated yaml.
old = "routing-mark: $routing_mark\nunified-delay: true\n"
if old not in s:
    print("ROUTING_MARK_LINE_NOT_FOUND")
    sys.exit(1)
s = s.replace(old, "$routing_mark_line\nunified-delay: true\n", 1)

# inject the assignment right before the heredoc block starts
heredoc_anchor = 'cat >"$TMPDIR"/set.yaml <<EOF\n'
if heredoc_anchor not in s:
    print("HEREDOC_ANCHOR_NOT_FOUND")
    sys.exit(1)
pre = (
    'if [ "$no_routing_mark" = "ON" ]; then routing_mark_line=""\n'
    + 'else routing_mark_line="routing-mark: $routing_mark"\n'
    + "fi\n"
)
s = s.replace(heredoc_anchor, pre + heredoc_anchor, 1)

with io.open(PATH, "w", encoding="utf-8") as f:
    f.write(s)
print("PATCHED_OK")
