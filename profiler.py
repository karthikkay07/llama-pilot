import psutil
import platform

def get_system_info():
      mem = psutil.virtual_memory()

      return {
            "os": platform.system(),
            "cpu": platform.processor(),
            "cpu_cores": psutil.cpu_count(logical=True),
            "ram_total_gb": round(mem.total / (1024**3), 2),
            "ram_available_gb": round(mem.available / (1024**3), 2),
            "ram_used_percent": mem.percent
      }

if __name__ == "__main__":
      info = get_system_info()
      for k,v in info.items():
            print(f"{k}: {v}")