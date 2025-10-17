# simulator.py
import simpy
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

# -----------------------------
# Load trained model & scaler
# -----------------------------
MODEL_PATH = "dvmpdl_baseline.h5"
SCALER_PATH = "scaler.save"

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    use_ml_scheduler = True
    print("Loaded DVMPDL model & scaler successfully.")
except Exception as e:
    print("Could not load DVMPDL model/scaler. Using heuristic scheduler.")
    print("Error:", e)
    model = None
    scaler = None
    use_ml_scheduler = False

# -----------------------------
# Classes
# -----------------------------
class Host:
    def __init__(self, env, id, p_idle=100, p_max=250, total_cpu=100):
        self.env = env
        self.id = id
        self.p_idle = p_idle
        self.p_max = p_max
        self.total_cpu = total_cpu
        self.vms = []
        self.last_time = env.now
        self.energy_joules = 0.0

    def power(self, util):
        return self.p_idle + (self.p_max - self.p_idle) * util

    def account_energy(self):
        now = self.env.now
        dt = now - self.last_time
        if dt <= 0:
            return
        util = sum(vm.cpu_demand for vm in self.vms) / self.total_cpu
        util = min(util, 1.0)
        p = self.power(util)  # Watts
        self.energy_joules += p * dt
        self.last_time = now

class VM:
    def __init__(self, env, id, host, vcpu_share=10):
        self.env = env
        self.id = id
        self.host = host
        self.vcpu_share = vcpu_share
        self.tasks = []
        host.vms.append(self)
        self.cpu_demand = 0.0  # CPU usage at current time

class Task:
    def __init__(self, id, length, cpu_req, arrival_time, deadline=None):
        self.id = id
        self.length = length
        self.cpu_req = cpu_req
        self.arrival_time = arrival_time
        self.deadline = deadline
        self.start_time = None
        self.finish_time = None

# -----------------------------
# Cloud Environment
# -----------------------------
class CloudEnvironment:
    def __init__(self, env, hosts, vms, tasks):
        self.env = env
        self.hosts = hosts
        self.vms = vms
        self.tasks = tasks
        self.completed_tasks = []
        self.metrics = []  # store time-series metrics
        self.env.process(self.simulate())

    def build_feature_vector(self, task, vm):
        """
        Build the feature vector exactly as in your CSV training data:
        task_size, cpu_demand, memory_demand, network_latency,
        io_operations, disk_usage, num_connections, priority_level
        """
        # Map your simulation variables to these 8 columns
        task_size = task.length                 # or your approximation
        cpu_demand = task.cpu_req
        memory_demand = vm.cpu_demand           # approximate memory usage
        network_latency = len(vm.tasks)         # approximate latency
        io_operations = vm.vcpu_share           # placeholder until modeled
        disk_usage = 0.0                        # placeholder
        num_connections = 0.0                   # placeholder
        priority_level = 1.0                    # placeholder

        feat = [
            task_size,
            cpu_demand,
            memory_demand,
            network_latency,
            io_operations,
            disk_usage,
            num_connections,
            priority_level
        ]
        # print("Feature vector shape:", len(feat))
        return feat

    def allocate_task(self, task):
        if use_ml_scheduler:
            # Evaluate each VM with DVMPDL
            vm_scores = []
            for vm in self.vms:
                feat = self.build_feature_vector(task, vm)
                # print("Feature vector shape:", len(feat))
                x_scaled = scaler.transform([feat])
                x_scaled = x_scaled.reshape((1, x_scaled.shape[1], 1))
                prob = model.predict(x_scaled, verbose=0)[0][0]
                vm_scores.append(prob)
            # Choose VM with highest predicted probability
            best_vm_index = int(np.argmax(vm_scores))
            vm = self.vms[best_vm_index]
        else:
            # fallback heuristic: least-loaded VM
            vm = min(self.vms, key=lambda v: len(v.tasks))

        vm.tasks.append(task)
        task.start_time = self.env.now
        return vm

    def simulate(self):
        for task in self.tasks:
            yield self.env.timeout(task.arrival_time - self.env.now)
            # update energy at each arrival
            self.update_energy_and_metrics()
            vm = self.allocate_task(task)
            self.env.process(self.execute_task(vm, task))

    def execute_task(self, vm, task):
        duration = task.length / vm.vcpu_share
        vm.cpu_demand += task.cpu_req
        yield self.env.timeout(duration)
        vm.cpu_demand -= task.cpu_req
        task.finish_time = self.env.now
        vm.tasks.remove(task)
        self.completed_tasks.append(task)
        # update metrics when task finishes
        self.update_energy_and_metrics()

    def update_energy_and_metrics(self):
        # update energy and collect VM metrics
        for host in self.hosts:
            host.account_energy()
        vm_utils = [vm.cpu_demand for vm in self.vms]
        vm_queue = [len(vm.tasks) for vm in self.vms]
        host_energy = [host.energy_joules for host in self.hosts]
        self.metrics.append({
            'time': self.env.now,
            'vm_utils': vm_utils,
            'vm_queue': vm_queue,
            'host_energy_joules': host_energy
        })

    def save_metrics(self, filename="simulation_metrics.csv"):
        """
        Save collected metrics to CSV (flattened).
        """
        rows = []
        for m in self.metrics:
            time = m['time']
            for i, (util, queue) in enumerate(zip(m['vm_utils'], m['vm_queue'])):
                rows.append({
                    'time': time,
                    'vm_id': i,
                    'cpu_demand': util,
                    'queue_length': queue,
                    'host_energy_joules': sum(m['host_energy_joules'])
                })
        pd.DataFrame(rows).to_csv(filename, index=False)
        print(f"Saved metrics to {filename}")

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    # Simple demo with random tasks
    import random

    env = simpy.Environment()

    # One host with 5 VMs
    hosts = [Host(env, id=1, p_idle=100, p_max=200, total_cpu=100)]
    vms = [VM(env, id=i, host=hosts[0], vcpu_share=10) for i in range(1, 6)]

    # Create 20 tasks arriving every 1 time unit
    tasks = []
    arrival = 0.0
    for i in range(20):
        length = random.uniform(5,15)
        cpu_req = random.uniform(1,5)
        arrival += 1.0
        tasks.append(Task(id=i, length=length, cpu_req=cpu_req, arrival_time=arrival))

    cloud = CloudEnvironment(env, hosts, vms, tasks)
    env.run()

    print("Completed tasks:", len(cloud.completed_tasks))
    for host in hosts:
        print(f"Host {host.id} Energy (kWh): {host.energy_joules/3_600_000:.4f}")

    # Save metrics to CSV
    cloud.save_metrics("simulation_metrics.csv")
