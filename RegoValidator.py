import subprocess

class RegoValidator:
    # Step 1: Download and set up OPA binary
    def setup_opa(self):
        print("? Downloading OPA...")
        subprocess.run(["curl", "-L", "-o", "opa", "https://openpolicyagent.org/downloads/latest/opa_linux_amd64"], check=True)
        subprocess.run(["chmod", "+x", "opa"], check=True)
        print("? OPA downloaded and made executable.\n")

    # Step 2: Check OPA version
    def check_opa_version(self):
        print("? Checking OPA version...")
        result = subprocess.run(["./opa", "version"], capture_output=True, text=True)
        print(result.stdout)
#setup_opa()
#check_opa_version()
