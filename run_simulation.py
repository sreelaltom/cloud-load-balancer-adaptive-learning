# run_simulation.py
import simpy
import pandas as pd
from simulator import Host, VM, Task, CloudEnvironment

env = simpy.Environment()

hosts = [Host(env, id=1, p_idle=100, p_max=250, total_cpu=100)]
vms = [VM(env, id=i, host=hosts[0], vcpu_share=10) for i in range(1, 6)]

tasks = []
arrival = 0
for i in range(20):
    length = 50 + i * 5
    cpu_req = 5
    arrival += 2
    tasks.append(Task(id=i, length=length, cpu_req=cpu_req, arrival_time=arrival))

cloud = CloudEnvironment(env, hosts, vms, tasks)

# Run full simulation until done
env.run(until=200)

# After simulation, make DataFrame of per-task metrics
df_tasks = pd.DataFrame(cloud.task_metrics)
print("\nPer-task metrics:")
print(df_tasks.head())

# Save to CSV
df_tasks.to_csv("per_task_metrics.csv", index=False)

# Also total host energy
for host in hosts:
    energy_kwh = host.energy_joules / (3600 * 1000)
    print(f"Host {host.id} Total Energy (kWh): {energy_kwh:.4f}")
