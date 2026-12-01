"""Check SSH identity, stage the verified replay and calibrate an owned Lambda GPU."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from scripts.wide_lambda import LambdaAPI, read_api_key

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO.parent / "wide-cloud-results"
KEY = Path.home()/".ssh/lambda_ai_ed25519"
LEDGER = Path.home()/".local/state/soe-rental/wide-lambda.json"


def invoke(*args):
    subprocess.run(list(map(str,args)), cwd=REPO, check=True)


def live_node(instance_id):
    ledger = json.loads(LEDGER.read_text())
    owned = next((v for v in ledger["resources"].values() if instance_id in v["instances"]), None)
    if owned is None:
        raise ValueError("Instance is outside this campaign ledger")
    node = LambdaAPI(read_api_key()).request("/instances/"+instance_id)
    if node["name"] != owned["label"] or "Open AI desktop" not in node["ssh_key_names"]:
        raise ValueError("Lambda instance name or SSH key binding differs from the reservation")
    return node, owned


def peer_replay(host, seed_id):
    """Copy the public replay directly between campaign VMs using a one-file SSH key."""
    import uuid
    peer, _ = live_node(seed_id)
    seed = peer["ip"]
    if seed == host:
        return
    tag = "soe-replay-" + uuid.uuid4().hex
    ident = "/tmp/" + tag
    def remote(ip, cmd, stdin=None):
        return subprocess.check_output(["ssh","-o","BatchMode=yes","-o","IdentitiesOnly=yes",
                     "-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=12","-i",str(KEY),
                     "ubuntu@"+ip, cmd],input=stdin,text=True)
    pub = remote(host, "ssh-keygen -q -t ed25519 -N '' -C " + tag + " -f " + ident +
                      " && cat " + ident + ".pub").strip()
    replay = "/home/ubuntu/soe-job/input/replay.npy"
    line = 'restrict,command="/bin/cat ' + replay + '" ' + pub
    seed_keys = remote(seed, "cat /etc/ssh/ssh_host_ed25519_key.pub").split()
    host_key = seed + " " + " ".join(seed_keys[:2])
    try:
        remote(seed, "umask 077; flock ~/.ssh/soe-peer.lock bash -c "+shlex.quote("cat >> ~/.ssh/authorized_keys"),line+"\n")
        remote(host, "umask 077; cat > " + ident + ".known", host_key+"\n")
        remote(host, "set -e; mkdir -p /home/ubuntu/soe-job/input; "
                     "ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile="
                     + ident + ".known -i " + ident + " ubuntu@" + seed + " replay > "+replay+".incoming; "
                     "mv "+replay+".incoming "+replay)
    finally:
        remote(host, "rm -f "+ident+" "+ident+".pub "+ident+".known")
        remote(seed, "flock ~/.ssh/soe-peer.lock bash -c "+shlex.quote("sed -i '/ "+tag+"$/d' ~/.ssh/authorized_keys"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id",required=True)
    parser.add_argument("--seed-id")
    parser.add_argument("--train", choices=("soe15","soe35","static25"))
    parser.add_argument("--microbatch",type=int,default=8)
    parser.add_argument("--save-every",type=int,default=512)
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--arm",default="soe")
    parser.add_argument("--rearm-only",action="store_true")
    args=parser.parse_args()
    end=time.monotonic()+660
    while time.monotonic()<end:
        node,owned=live_node(args.id)
        host=node.get("ip")
        if host and node["status"] in ("active","booting"):
            test=subprocess.run(["ssh","-o","BatchMode=yes","-o","IdentitiesOnly=yes",
                        "-o","StrictHostKeyChecking=accept-new","-o","ConnectTimeout=5",
                        "-i",str(KEY),"ubuntu@"+host,
                        "id -un && hostname && nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader"],
                        text=True,capture_output=True,timeout=22)
            if test.returncode==0:
                if test.stdout.splitlines()[0].strip()!="ubuntu": raise ValueError("Unexpected SSH username")
                print("Verified",node["name"],args.id,host,test.stdout.strip(),flush=True)
                break
        time.sleep(6)
    else: raise TimeoutError("SSH did not become available")
    invoke(sys.executable,"-m","scripts.wide_deadline","arm","--host",host,"--instance-id",args.id,
           "--ssh-key",KEY,"--known-hosts",Path.home()/".ssh/known_hosts","--deadline",owned["deadline_at"],
           "--api-token-file",Path.home()/".config/soe-rental/api-key","--validation","ledger","--resource-label",owned["label"])
    if args.rearm_only:return
    if args.seed_id:
        try:
            peer_replay(host, args.seed_id)
        except subprocess.SubprocessError as exc:
            print("Peer copy unavailable; using local verified replay:", exc, flush=True)
    replay=REPO.parent/"fineweb-followup/base/jan7_d12_replay.npy"
    invoke(sys.executable,"-u","-m","scripts.wide_remote","prepare",host,"--source",REPO,"--replay",replay)
    if args.pilot:
        cmd=[sys.executable,"-u","-m","scripts.wide_remote","pilot",host,"--arm",args.arm,
             "--microbatches","4","8","16","--warm-updates","1","--timed-updates","3","--max-minutes","6"]
        invoke(*cmd)
        receipt=subprocess.check_output(["ssh","-o","BatchMode=yes","-o","IdentitiesOnly=yes","-o","StrictHostKeyChecking=yes",
                "-i",str(KEY),"ubuntu@"+host,"cat /home/ubuntu/soe-job/pilot-"+shlex.quote(args.arm)+".json"],text=True)
        result=json.loads(receipt)
        if not result["candidates"]:raise ValueError("Empty pilot")
        out=RESULTS/("pilot-"+args.id+".json")
        out.write_text(json.dumps(result,indent=2)+"\n")

    if args.train:
        os.execv(sys.executable,[sys.executable,"-u","-m","scripts.wide_cloud_train","--id",args.id,"--host",host,"--arms",args.train,"--microbatch",str(args.microbatch),"--save-every",str(args.save_every)])

if __name__=="__main__":
    main()
