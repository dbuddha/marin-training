import json, os, subprocess, sys, time
end = 1796515200
m, delay = sys.argv[1], sys.argv[2]
h = end - int(time.time())
env = dict(os.environ, P9_ONE="1", P9_CLAIM="llama_off", P9_DELAY=delay)
out = subprocess.run([sys.executable, "launch.py", f"main_llama_off{m}", "NVIDIA H100 80GB HBM3", str(h), str(h - 1500), "1", "60", "1", "150"], env=env, capture_output=True, text=True).stdout
print(out)
pid = json.loads(out)["data"]["podFindAndDeployOnDemand"]["id"]
with open("pods.txt", "a") as f:
    f.write(f"{pid} main_llama_off{m} (1xH100 official, claims llama_off, delay {delay}s) start {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} rate 4.39 hard to 00:00Z (max ~${h / 3600 * 4.39:.1f})\n")
subprocess.Popen(["nohup", "bash", "watchdog.sh", pid, str(end)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
print(pid)
