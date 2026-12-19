import subprocess,sys
subprocess.run(['scp',*sys.argv[1:],'research@YOUR_SERVER:/opt/aerial-audit/LAE-DINO-clean/_r6_20261213/'],check=True)
