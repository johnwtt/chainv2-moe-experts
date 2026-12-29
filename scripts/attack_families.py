"""Frozen evaluation taxonomy. Campaign labels describe sessions, not packet intent."""
FAMILIES = ('benign','recon_scan','brute_force','c2_tasking_beacon','lateral_movement','exfiltration','tool_transfer')
SCENARIO_FAMILY = {
    'benign':'benign',
    'T1018-7_ping_sweep':'recon_scan',
    'T1046-1_bash_portscan':'recon_scan',
    'T1046-2_nmap_sS':'recon_scan',
    'T1046-12_nmap_sV':'recon_scan',
    'T1595.003-1_wordlist':'recon_scan',
    'T1016.001-2_ping_check':'recon_scan',
    'T1059.004-1_bash_ping':'recon_scan',
    'T1110.004-1_ssh_stuff':'brute_force',
    'T1048-1_ssh_exfil':'exfiltration',
    'T1048-4_dns_exfil':'exfiltration',
    'T1048.002-3_wget_file':'exfiltration',
    'T1048.002-4_wget_text':'exfiltration',
    'T1567.004-2_webhook_d':'exfiltration',
    'T1567.004-3_webhook_s':'exfiltration',
    'T1132.001-1_b64_curl':'exfiltration',
    'T1105-4_scp_pull':'tool_transfer',
    'T1105-6_sftp_pull':'tool_transfer',
    'T1105-14_whois_dl':'tool_transfer',
    'T1105-3_scp_push':'lateral_movement',
    'T1105-5_sftp_push':'lateral_movement',
    'T1571-2_uncommon_port':'c2_tasking_beacon',
    'T1071.001-3_bad_UA':'c2_tasking_beacon',
    'T1568.002-1_dga':'c2_tasking_beacon',
    'CALDERA_Worm':'lateral_movement',
    'CALDERA_Discovery':'c2_tasking_beacon',
    'CALDERA_Check':'c2_tasking_beacon',
    'CALDERA_Thief':'c2_tasking_beacon',
    'CALDERA_Ransack':'c2_tasking_beacon',
    'CALDERA_Super_Spy':'c2_tasking_beacon',
    'CALDERA_ML_Model_Thief':'c2_tasking_beacon',
    'CALDERA_Advanced_Thief':'c2_tasking_beacon',
    'CALDERA_Nosy_Neighbor':'c2_tasking_beacon',
    'CALDERA_Tensormancer':'c2_tasking_beacon',
    'CALDERA_Advanced_Thief_via_FTP':'c2_tasking_beacon',
    'CALDERA_ML_Model_Evader':'c2_tasking_beacon',
    'CALDERA_Terminal':'c2_tasking_beacon',
}


def families_for(scenarios):
    unknown=set(scenarios)-set(SCENARIO_FAMILY)
    if unknown: raise ValueError('Unmapped scenario labels: '+repr(sorted(unknown)))
    return [SCENARIO_FAMILY[s] for s in scenarios]
