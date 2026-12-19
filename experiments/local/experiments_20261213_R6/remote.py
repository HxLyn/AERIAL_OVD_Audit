import sys,subprocess
s=sys.stdin.read().replace('\r','');sys.exit(subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','research@YOUR_SERVER','cd /opt/aerial-audit/LAE-DINO-clean && bash -s'],input=(s+'\n').encode()).returncode)
