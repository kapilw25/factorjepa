# Profile: gpu-watchdog (factorjepa)

Added Sun Dec 27 2026 for the ICWM GPU box (vast.ai container 68316830, RTX PRO 6000 Blackwell Max-Q 96 GB, 450 GB disk,
20 cores, 125 GB RAM; booted 3:38 AM PST). Owner the same day: keep utilization above 85%, alert at once below 50%, an hourly
picture of every GPU task with the 15-minute average. Owner update the same day: alert under 25%, not 50%. The phone alert fires when every sample of the last 10 minutes is under
25% (10 minutes, so one model load between two jobs does not page the owner).

```json
{"host": "85.10.96.129", "port": 53055, "user": "root",
 "sample_seconds": 30, "min_util": 85,
 "lane_status_glob": "/root/lanes/lane*_status.txt",
 "lane_jobs_glob": "/root/lanes/lane[A-Z].txt",
 "log_dir": "/root/factorjepa/logs",
 "stall_min": 30, "disk_min_gb": 30,
 "alert_util": 25, "alert_minutes": 10, "report_minutes": 1440,
 "util_log": "/root/gpu_util.log"}
```
