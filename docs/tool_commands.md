GPU:
```
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | awk -F',' '{print $1}' | xargs -r kill -9
```

Process:
```
ps -eo pid=,ppid=,args= | awk '/modules\/[a-z0-9_]+\/[a-z0-9_]+_process --robot_name/{f="/proc/"$2"/comm";c="";getline c<f;close(f);if(c=="systemd"||c=="init")print $1}' | xargs -r kill -9
```
