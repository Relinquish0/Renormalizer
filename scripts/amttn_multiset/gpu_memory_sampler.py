"""NVML sampling without CUDA synchronization or tensor reads."""
import copy,os,threading,time

class GpuMemorySampler:
    def __init__(self,bus_ids,interval=.5):
        import pynvml as nv
        self.nv=nv;nv.nvmlInit();self.buses=list(bus_ids)
        self.handles=[nv.nvmlDeviceGetHandleByPciBusId(bus) for bus in self.buses]
        self.interval=interval;self.phase='setup';self.lock=threading.Lock();self.closed=False
        self.page_size=os.sysconf('SC_PAGE_SIZE')
        self.data=dict(interval_seconds=interval,definition='NVML sampled framebuffer usage, not managed virtual allocations',
                       phases={},errors=[],error_count=0)
        self.stop_event=threading.Event();self.sample()
        self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start()
    def sample(self):
        used=[];own=[]
        for handle in self.handles:
            used.append(int(self.nv.nvmlDeviceGetMemoryInfo(handle).used))
            total=0
            for process in self.nv.nvmlDeviceGetComputeRunningProcesses(handle):
                if process.pid==os.getpid() and 0<=process.usedGpuMemory<2**60:total+=process.usedGpuMemory
            own.append(int(total))
        with self.lock:
            phase=self.data['phases'].setdefault(self.phase,dict(samples=0,device_peak_bytes=[0]*len(used),
                process_peak_bytes=[0]*len(used),aggregate_device_sample_peak_bytes=0,aggregate_process_sample_peak_bytes=0,
                host_rss_sample_peak_bytes=0))
            with open('/proc/self/statm') as stream:rss=int(stream.read().split()[1])*self.page_size
            phase['host_rss_sample_peak_bytes']=max(phase['host_rss_sample_peak_bytes'],rss)
            phase['samples']+=1
            phase['device_peak_bytes']=[max(a,b) for a,b in zip(phase['device_peak_bytes'],used)]
            phase['process_peak_bytes']=[max(a,b) for a,b in zip(phase['process_peak_bytes'],own)]
            phase['aggregate_device_sample_peak_bytes']=max(phase['aggregate_device_sample_peak_bytes'],sum(used))
            phase['aggregate_process_sample_peak_bytes']=max(phase['aggregate_process_sample_peak_bytes'],sum(own))
    def loop(self):
        while not self.stop_event.wait(self.interval):
            try:self.sample()
            except Exception as error:
                with self.lock:
                    self.data['error_count']+=1
                    if len(self.data['errors'])<10:self.data['errors'].append(repr(error))
    def set_phase(self,phase):
        self.sample()
        with self.lock:self.phase=phase
        self.sample()
    def snapshot(self):
        with self.lock:return copy.deepcopy(self.data)
    def close(self):
        if self.closed:return self.snapshot()
        self.stop_event.set();self.thread.join(timeout=3)
        self.sample();result=self.snapshot();self.nv.nvmlShutdown();self.closed=True;return result
