from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple


def _run_argv(argv: List[str]) -> Tuple[int, str]:
    """Direct argv exec. Must be used for nft rules containing '<' to avoid shell redirection."""
    try:
        p = subprocess.run(argv, capture_output=True, text=True)
        out = (p.stdout or "") + (p.stderr or "")
        return p.returncode, out
    except FileNotFoundError as e:
        return 127, str(e)


def _must_argv(argv: List[str]) -> str:
    rc, out = _run_argv(argv)
    if rc != 0:
        raise RuntimeError(f"command failed (rc={rc}): {' '.join(argv)}\n{out}")
    return out


def _run_shell(cmd: str) -> Tuple[int, str]:
    """Use shell for commands that don't contain '<' (e.g., nft add chain with {...} block, tc, iptables)."""
    p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    out = (p.stdout or "") + (p.stderr or "")
    return p.returncode, out


def _must_shell(cmd: str) -> str:
    rc, out = _run_shell(cmd)
    if rc != 0:
        raise RuntimeError(f"command failed (rc={rc}): {cmd}\n{out}")
    return out


@dataclass
class ActuationCfg:
    tun_business: str = "ogstunb"
    tun_control: str = "ogstunc"

    tc_rate_mbps_min: int = 5
    tc_rate_mbps_max: int = 200
    apply_tc: bool = False

    redirect_enable: bool = True
    redirect_proto: str = "udp"
    redirect_dport: int = 9000
    honeypot_port: int = 19000

    patch_enable: bool = True

    redirect_chain: str = "PREROUTING"
    redirect_iif: str = "auto"          # "ogstunb" or "auto"
    nat_backend: str = "nft"            # "nft" or "iptables"
    redirect_src_cidr: str = "10.45.0.0/16"
    redirect_dst_ip: Optional[str] = None  # service/container ip (optional)
    # Validation-only switch: when true, do not require dst_ip match for redirect rule.
    # Keep default false so paper/AADS/other modes remain unchanged.
    redirect_relax_dst_match: bool = False
    redirect_apply_output: bool = True
    redirect_apply_prerouting: bool = False
    path_probe_enable: bool = True

    ipt_bin: str = "iptables-nft"


class RealActuator:
    """
    alpha: honeynet redirect probability
    theta: tc throttling intensity (optional)
    eta  : patch (best-effort)
    """

    def __init__(self, cfg: ActuationCfg):
        self.cfg = cfg
        self._nft_family = "inet"
        self._nft_table = "paper_nat_real"
        self._nft_chain = "prerouting"
        self._nft_chain_output = "output_probe"
        self._nft_comment = "slice-redirect"
        self._nft_comment_output = "slice-output-probe"
        self._probe_table = "paper_probe_real"
        self._probe_chain_output = "probe_output"
        self._probe_chain_postroute = "probe_postrouting"
        self._probe_comment = "filter-probe"
        self._path_probe_table = "paper_path_probe_real"
        self._path_probe_comment_out = "path-probe-output"
        self._path_probe_comment_post = "path-probe-postrouting"
        self._path_probe_comment_pre = "path-probe-prerouting"
        self._probe_ready = False
        self._path_probe_ready = False
        self._base_ready = False
        self._redirect_rule_key: Optional[Tuple[Any, ...]] = None
        self._redirect_rule_P: Optional[int] = None
        self._redirect_handle_out: Optional[int] = None
        self._redirect_handle_pre: Optional[int] = None

    # ---------------- base setup ----------------
    def ensure_base_rules(self) -> None:
        if self.cfg.redirect_enable:
            self._ensure_redirect_infra()
            self._ensure_redirect_rule(prob=0.0)
        else:
            # Remove stale redirect rules from a previous run (e.g. paper -> AADS).
            # When redirect is off, apply() never calls _ensure_redirect_rule, so without
            # this cleanup, nft/iptables REDIRECT to honeypot would persist in the kernel.
            if self.cfg.nat_backend.lower() == "nft":
                self._delete_old_nft_rules(ensure_table=False)
                print("[NFT-REDIR] redirect_enable=false: cleared stale slice-redirect rules (if any)")
            else:
                self._iptables_delete_redirect_rule()
                print("[IPT-REDIR] redirect_enable=false: deleted stale REDIRECT rule (if any)")
            self._redirect_rule_key = None
            self._redirect_rule_P = None
            self._redirect_handle_out = None
            self._redirect_handle_pre = None

        if self.cfg.apply_tc:
            self._ensure_tc_base()

        self._ensure_filter_probe()
        if bool(self.cfg.path_probe_enable):
            self._ensure_path_probe()
        self._base_ready = True

    def _delete_old_probe_rules(self) -> None:
        """Remove stale filter-probe rules so daddr matches the current redirect_dst_ip."""
        fam = self._nft_family
        tbl = self._probe_table
        rc, _ = _run_argv(["nft", "list", "table", fam, tbl])
        if rc != 0:
            return
        for chain in (self._probe_chain_output, self._probe_chain_postroute):
            rc, txt = _run_shell(
                f"nft -a list chain {fam} {tbl} {chain} 2>/dev/null || true"
            )
            for ln in (txt or "").splitlines():
                if self._probe_comment not in ln:
                    continue
                m = re.search(r"handle\s+(\d+)", ln)
                if m:
                    _run_shell(
                        f"nft delete rule {fam} {tbl} {chain} handle {m.group(1)} "
                        f">/dev/null 2>&1 || true"
                    )

    # ---------------- persistent filter probe ----------------
    def _ensure_filter_probe(self) -> None:
        if self._probe_ready:
            return
        fam = self._nft_family
        tbl = self._probe_table

        rc, _ = _run_argv(["nft", "list", "table", fam, tbl])
        if rc != 0:
            _must_argv(["nft", "add", "table", fam, tbl])

        self._delete_old_probe_rules()

        for chain, hook in [(self._probe_chain_output, "output"),
                            (self._probe_chain_postroute, "postrouting")]:
            rc, _ = _run_argv(["nft", "list", "chain", fam, tbl, chain])
            if rc != 0:
                chain_def = f"{{ type filter hook {hook} priority 0; policy accept; }}"
                _must_shell(f"nft add chain {fam} {tbl} {chain} '{chain_def}'")

            proto = (self.cfg.redirect_proto or "udp").lower()
            match_mode = "relaxed-dport-only" if bool(self.cfg.redirect_relax_dst_match) else "strict-daddr"
            argv: list[str] = ["nft", "add", "rule", fam, tbl, chain]
            if (self.cfg.redirect_dst_ip is not None) and (not bool(self.cfg.redirect_relax_dst_match)):
                argv += ["ip", "daddr", self.cfg.redirect_dst_ip]
            argv += [proto, "dport", str(int(self.cfg.redirect_dport))]
            argv += ["counter", "comment", self._probe_comment]
            print(f"[NFT-PROBE] mode={match_mode} {' '.join(argv)}")
            _must_argv(argv)

        self._probe_ready = True

    # ---------------- path probe (only counters, no redirect) ----------------
    def _ensure_path_probe(self) -> None:
        if self._path_probe_ready:
            return
        fam = self._nft_family
        tbl = self._path_probe_table
        rc, _ = _run_argv(["nft", "list", "table", fam, tbl])
        if rc != 0:
            _must_argv(["nft", "add", "table", fam, tbl])

        for chain, hook in [
            ("path_output", "output"),
            ("path_postrouting", "postrouting"),
            ("path_prerouting", "prerouting"),
        ]:
            rc, _ = _run_argv(["nft", "list", "chain", fam, tbl, chain])
            if rc != 0:
                chain_def = f"{{ type filter hook {hook} priority 0; policy accept; }}"
                _must_shell(f"nft add chain {fam} {tbl} {chain} '{chain_def}'")

        proto = (self.cfg.redirect_proto or "udp").lower()
        if proto not in ("udp", "tcp"):
            proto = "udp"
        dport = str(int(self.cfg.redirect_dport))
        for chain, comment in [
            ("path_output", self._path_probe_comment_out),
            ("path_postrouting", self._path_probe_comment_post),
            ("path_prerouting", self._path_probe_comment_pre),
        ]:
            # clear stale probe rule with same comment
            rc, txt = _run_shell(f"nft -a list chain {fam} {tbl} {chain} 2>/dev/null || true")
            for ln in (txt or "").splitlines():
                if comment not in ln:
                    continue
                m = re.search(r"handle\s+(\d+)", ln)
                if m:
                    _run_shell(f"nft delete rule {fam} {tbl} {chain} handle {m.group(1)} >/dev/null 2>&1 || true")
            argv = ["nft", "add", "rule", fam, tbl, chain, proto, "dport", dport, "counter", "comment", comment]
            _must_argv(argv)
        self._path_probe_ready = True
        print("[NFT-PATH-PROBE] ensured output/postrouting/prerouting probes")

    # ---------------- tc base ----------------
    def _ensure_tc_base(self) -> None:
        for dev in [self.cfg.tun_business, self.cfg.tun_control]:
            rc, qdisc_out = _run_shell(f"tc qdisc show dev {dev} | head -n 1")
            qdisc_out = (qdisc_out or "").strip()
            has_root = ("root" in qdisc_out)
            has_htb = ("htb" in qdisc_out)

            if not has_root:
                rc1, _ = _run_shell(f"tc qdisc add dev {dev} root handle 1: htb default 10")
                if rc1 != 0:
                    _run_shell(f"tc qdisc del dev {dev} root 2>/dev/null || true")
                    _must_shell(f"tc qdisc add dev {dev} root handle 1: htb default 10")
            else:
                if not has_htb:
                    rc2, _ = _run_shell(f"tc qdisc replace dev {dev} root handle 1: htb default 10")
                    if rc2 != 0:
                        _run_shell(f"tc qdisc del dev {dev} root 2>/dev/null || true")
                        _must_shell(f"tc qdisc add dev {dev} root handle 1: htb default 10")

            rate = int(self.cfg.tc_rate_mbps_max)
            rc3, _ = _run_shell(f"tc class show dev {dev} | grep -q '1:10'")
            if rc3 == 0:
                _run_shell(
                    f"tc class change dev {dev} parent 1: classid 1:10 "
                    f"htb rate {rate}mbit ceil {rate}mbit 2>/dev/null || true"
                )
            else:
                _run_shell(
                    f"tc class add dev {dev} parent 1: classid 1:10 "
                    f"htb rate {rate}mbit ceil {rate}mbit 2>/dev/null || true"
                )

    # ---------------- redirect infra ----------------
    def _ensure_redirect_infra(self) -> None:
        if self.cfg.nat_backend.lower() == "nft":
            self._ensure_nft_table_chain()

    def _ensure_nft_table_chain(self) -> None:
        """
        Ensure:
          table: inet paper_nat_real
          chain: prerouting (type nat hook prerouting priority -100; policy accept;)
          chain: output_probe (type nat hook output priority -100; policy accept;)
        """
        # table
        rc, _ = _run_argv(["nft", "list", "table", self._nft_family, self._nft_table])
        if rc != 0:
            _must_argv(["nft", "add", "table", self._nft_family, self._nft_table])

        # prerouting chain
        rc, _ = _run_argv(["nft", "list", "chain", self._nft_family, self._nft_table, self._nft_chain])
        if rc != 0:
            chain_def = "{ type nat hook prerouting priority -100; policy accept; }"
            _must_shell(f"nft add chain {self._nft_family} {self._nft_table} {self._nft_chain} '{chain_def}'")

        # output chain (probe for locally-generated traffic)
        rc, _ = _run_argv(["nft", "list", "chain", self._nft_family, self._nft_table, self._nft_chain_output])
        if rc != 0:
            chain_def = "{ type nat hook output priority -100; policy accept; }"
            _must_shell(f"nft add chain {self._nft_family} {self._nft_table} {self._nft_chain_output} '{chain_def}'")

    # ---------------- redirect rule ----------------
    def _ensure_redirect_rule(self, prob: float, log: bool = True) -> None:
        if self.cfg.nat_backend.lower() == "nft":
            self._ensure_redirect_rule_nft(prob, log=log)
        else:
            self._ensure_redirect_rule_iptables(prob)

    def _nft_iif_clause_argv(self) -> List[str]:
        iif = (self.cfg.redirect_iif or "").strip()
        if iif.lower() in ("", "auto", "--", "none"):
            return []
        # prefer iifname for inet family
        return ["iifname", iif]

    def _delete_old_nft_rules(self, ensure_table: bool = True) -> None:
        if ensure_table:
            self._ensure_nft_table_chain()
        else:
            rc, _ = _run_argv(["nft", "list", "table", self._nft_family, self._nft_table])
            if rc != 0:
                return
        for chain, comment in [(self._nft_chain, self._nft_comment),
                               (self._nft_chain_output, self._nft_comment_output)]:
            rc, txt = _run_shell(
                f"nft -a list chain {self._nft_family} {self._nft_table} {chain} 2>/dev/null || true"
            )
            for ln in (txt or "").splitlines():
                if comment not in ln:
                    continue
                m = re.search(r"handle\s+(\d+)", ln)
                if m:
                    _run_shell(
                        f"nft delete rule {self._nft_family} {self._nft_table} {chain} handle {m.group(1)} >/dev/null 2>&1 || true"
                    )
        self._redirect_handle_out = None
        self._redirect_handle_pre = None

    def _find_rule_handle(self, table: str, chain: str, comment: str) -> Optional[int]:
        rc, txt = _run_shell(
            f"nft -a list chain {self._nft_family} {table} {chain} 2>/dev/null || true"
        )
        if rc != 0:
            return None
        handle: Optional[int] = None
        for ln in (txt or "").splitlines():
            if comment not in ln:
                continue
            m = re.search(r"handle\s+(\d+)", ln)
            if not m:
                continue
            h = int(m.group(1))
            if (handle is None) or (h > handle):
                handle = h
        return handle

    def _ensure_redirect_rule_nft(self, prob: float, log: bool = True) -> None:
        """
        Insert redirect rule in OUTPUT chain (for locally-generated attack traffic)
        and a counter-only rule in PREROUTING (for external traffic monitoring).
        """
        P = int(max(0.0, min(1.0, float(prob))) * 10000)
        proto = (self.cfg.redirect_proto or "udp").lower()
        if proto not in ("udp", "tcp"):
            proto = "udp"
        match_mode = "relaxed-dport-only" if bool(self.cfg.redirect_relax_dst_match) else "strict-daddr"
        key_dst = None if bool(self.cfg.redirect_relax_dst_match) else (
            str(self.cfg.redirect_dst_ip) if self.cfg.redirect_dst_ip is not None else None
        )
        rule_key = (
            self._nft_family,
            self._nft_table,
            self._nft_chain,
            self._nft_chain_output,
            proto,
            int(self.cfg.redirect_dport),
            key_dst,
            bool(self.cfg.redirect_relax_dst_match),
            self._nft_iif_clause_argv(),
            bool(self.cfg.redirect_apply_output),
            bool(self.cfg.redirect_apply_prerouting),
        )
        can_reuse = (
            self._redirect_rule_key == rule_key
            and self._redirect_rule_P == P
            and self._redirect_handle_out is not None
        )
        if can_reuse:
            if log:
                print(
                    f"[NFT-REDIR-STATE] mode={match_mode} reused existing redirect rule  P={P} "
                    f"rule_key={rule_key} handle_out={self._redirect_handle_out} handle_pre={self._redirect_handle_pre}"
                )
            return

        # Conntrack may pin nat decision for UDP flow tuple. When P turns from 0 to >0
        # or key changes, release matching tuples so NAT can re-evaluate.
        need_reflow = ((self._redirect_rule_P == 0 and P > 0) or (self._redirect_rule_key != rule_key))
        if need_reflow:
            self._flush_udp_conntrack_for_redirect(log=log)

        self._ensure_nft_table_chain()
        self._delete_old_nft_rules()

        def _match_argv() -> List[str]:
            parts: List[str] = []
            if (self.cfg.redirect_dst_ip is not None) and (not bool(self.cfg.redirect_relax_dst_match)):
                parts += ["ip", "daddr", self.cfg.redirect_dst_ip]
            parts += [proto, "dport", str(int(self.cfg.redirect_dport))]
            return parts

        if bool(self.cfg.redirect_apply_output):
            # OUTPUT chain: redirect for locally generated attack traffic
            argv_out: List[str] = ["nft", "insert", "rule", self._nft_family, self._nft_table, self._nft_chain_output]
            argv_out += _match_argv()
            argv_out += ["numgen", "random", "mod", "10000", "<", str(P)]
            argv_out += ["counter", "redirect", "to", f":{int(self.cfg.honeypot_port)}"]
            argv_out += ["comment", self._nft_comment_output]
            if log:
                print(f"[NFT-REDIR-OUT] {' '.join(argv_out)}")
            _must_argv(argv_out)
            self._redirect_handle_out = self._find_rule_handle(self._nft_table, self._nft_chain_output, self._nft_comment_output)
        else:
            self._redirect_handle_out = None

        argv_pre: List[str] = ["nft", "insert", "rule", self._nft_family, self._nft_table, self._nft_chain]
        argv_pre += self._nft_iif_clause_argv()
        argv_pre += _match_argv()
        if bool(self.cfg.redirect_apply_prerouting):
            argv_pre += ["numgen", "random", "mod", "10000", "<", str(P), "counter", "redirect", "to", f":{int(self.cfg.honeypot_port)}"]
            if log:
                print(f"[NFT-REDIR-PRE] {' '.join(argv_pre + ['comment', self._nft_comment])}")
        else:
            argv_pre += ["counter"]
            if log:
                print(f"[NFT-CTR-PRE] {' '.join(argv_pre + ['comment', self._nft_comment])}")
        argv_pre += ["comment", self._nft_comment]
        _must_argv(argv_pre)
        self._redirect_handle_pre = self._find_rule_handle(self._nft_table, self._nft_chain, self._nft_comment)
        self._redirect_rule_key = rule_key
        self._redirect_rule_P = P
        if log:
            print(
                f"[NFT-REDIR-STATE] mode={match_mode} reinstalled redirect rule  P={P} "
                f"rule_key={rule_key} handle_out={self._redirect_handle_out} handle_pre={self._redirect_handle_pre}"
            )

    def _flush_udp_conntrack_for_redirect(self, log: bool = True) -> None:
        dport = int(self.cfg.redirect_dport)
        dst_ip = (
            str(self.cfg.redirect_dst_ip).strip()
            if (self.cfg.redirect_dst_ip is not None and not bool(self.cfg.redirect_relax_dst_match))
            else ""
        )
        match_mode = "relaxed-dport-only" if bool(self.cfg.redirect_relax_dst_match) else "strict-daddr"
        cmd = ["conntrack", "-D", "-p", "udp", "--dport", str(dport)]
        if dst_ip:
            cmd += ["-d", dst_ip]
        rc, out = _run_argv(cmd)
        if rc == 0:
            if log:
                print(f"[NFT-CONNTRACK] mode={match_mode} flushing udp flow for redirect re-evaluation: {' '.join(cmd)}")
        elif log:
            print(
                f"[NFT-CONNTRACK][WARN] mode={match_mode} flush failed rc={rc} cmd={' '.join(cmd)} "
                f"out={(out or '').strip()[:200]}"
            )

    def _iptables_delete_redirect_rule(self) -> None:
        ipt = self.cfg.ipt_bin
        _run_shell(
            f'{ipt} -t nat -D {self.cfg.redirect_chain} -s {self.cfg.redirect_src_cidr} '
            f'-p {self.cfg.redirect_proto} --dport {self.cfg.redirect_dport} '
            f'-j REDIRECT --to-ports {self.cfg.honeypot_port} 2>/dev/null || true'
        )

    def _ensure_redirect_rule_iptables(self, prob: float) -> None:
        ipt = self.cfg.ipt_bin
        enable = float(prob) > 1e-9

        self._iptables_delete_redirect_rule()
        if enable:
            _must_shell(
                f'{ipt} -t nat -A {self.cfg.redirect_chain} -s {self.cfg.redirect_src_cidr} '
                f'-p {self.cfg.redirect_proto} --dport {self.cfg.redirect_dport} '
                f'-j REDIRECT --to-ports {self.cfg.honeypot_port}'
            )

    # ---------------- apply action ----------------
    def apply(self, alpha: float, theta: float, eta: float, ue_ips: List[str], log: bool = True) -> None:
        if not self._base_ready:
            self.ensure_base_rules()

        if self.cfg.redirect_enable:
            self._ensure_redirect_rule(prob=float(alpha), log=log)

        if self.cfg.apply_tc:
            rate = int(self.cfg.tc_rate_mbps_min + (self.cfg.tc_rate_mbps_max - self.cfg.tc_rate_mbps_min) * float(theta))
            rate = max(self.cfg.tc_rate_mbps_min, min(self.cfg.tc_rate_mbps_max, rate))
            for dev in [self.cfg.tun_business, self.cfg.tun_control]:
                _run_shell(
                    f"tc class change dev {dev} parent 1: classid 1:10 "
                    f"htb rate {rate}mbit ceil {rate}mbit 2>/dev/null || true"
                )

        _ = eta
        _ = ue_ips

    # ---------------- counters ----------------
    def _read_nft_counter(self, table: str, chain: str, comment: str, handle: Optional[int] = None) -> tuple[int, int]:
        rc, txt = _run_shell(
            f"nft list chain {self._nft_family} {table} {chain} 2>/dev/null || true"
        )
        pkts = 0
        bytes_ = 0
        for ln in (txt or "").splitlines():
            if comment not in ln:
                continue
            if handle is not None:
                mh = re.search(r"handle\s+(\d+)", ln)
                if (not mh) or (int(mh.group(1)) != int(handle)):
                    continue
            m = re.search(r"counter\s+packets\s+(\d+)\s+bytes\s+(\d+)", ln)
            if m:
                pkts = int(m.group(1))
                bytes_ = int(m.group(2))
                if handle is not None:
                    break
        return pkts, bytes_

    def dump_counters(self, log: bool = True) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "nat_pkts": 0, "redirect_pkts": 0,
            "filter_output_pkts": 0, "filter_postrouting_pkts": 0,
            "nat_bytes": 0, "redirect_bytes": 0,
            "filter_output_bytes": 0, "filter_postrouting_bytes": 0,
        }

        if self.cfg.nat_backend.lower() == "nft":
            try:
                self._ensure_nft_table_chain()
                if bool(self.cfg.path_probe_enable):
                    self._ensure_path_probe()
            except Exception:
                return out

            pre_ctr, pre_bytes = self._read_nft_counter(
                self._nft_table, self._nft_chain, self._nft_comment, handle=self._redirect_handle_pre
            )
            redir_ctr, redir_bytes = self._read_nft_counter(
                self._nft_table, self._nft_chain_output, self._nft_comment_output, handle=self._redirect_handle_out
            )
            f_out, f_out_bytes = self._read_nft_counter(self._probe_table, self._probe_chain_output, self._probe_comment)
            f_post, f_post_bytes = self._read_nft_counter(self._probe_table, self._probe_chain_postroute, self._probe_comment)
            path_out, path_out_bytes = self._read_nft_counter(self._path_probe_table, "path_output", self._path_probe_comment_out)
            path_post, path_post_bytes = self._read_nft_counter(self._path_probe_table, "path_postrouting", self._path_probe_comment_post)
            path_pre, path_pre_bytes = self._read_nft_counter(self._path_probe_table, "path_prerouting", self._path_probe_comment_pre)
            out["nat_pkts"] = pre_ctr
            out["redirect_pkts"] = redir_ctr
            out["filter_output_pkts"] = f_out
            out["filter_postrouting_pkts"] = f_post
            out["nat_bytes"] = pre_bytes
            out["redirect_bytes"] = redir_bytes
            out["filter_output_bytes"] = f_out_bytes
            out["filter_postrouting_bytes"] = f_post_bytes
            out["path_out_pkts"] = path_out
            out["path_out_bytes"] = path_out_bytes
            out["path_post_pkts"] = path_post
            out["path_post_bytes"] = path_post_bytes
            out["path_pre_pkts"] = path_pre
            out["path_pre_bytes"] = path_pre_bytes
            if log:
                print(
                    f"[CTR] pre_ctr={pre_ctr}/{pre_bytes}B  redir={redir_ctr}/{redir_bytes}B  "
                    f"filt_out={f_out}/{f_out_bytes}B  filt_post={f_post}/{f_post_bytes}B"
                )
                print(
                    f"[NFT-PATH-CTR] out={path_out}/{path_out_bytes}B "
                    f"post={path_post}/{path_post_bytes}B pre={path_pre}/{path_pre_bytes}B"
                )
                print(
                    f"[NFT-REDIR-CTR] rule=P{self._redirect_rule_P} "
                    f"handle_out={self._redirect_handle_out} handle_pre={self._redirect_handle_pre} "
                    f"pkts={redir_ctr} bytes={redir_bytes} reused={(self._redirect_handle_out is not None)}"
                )
            return out

        rc, txt = _run_shell(f"{self.cfg.ipt_bin} -t nat -nvL {self.cfg.redirect_chain} 2>/dev/null || true")
        out["iptables_nat_dump"] = txt
        return out



