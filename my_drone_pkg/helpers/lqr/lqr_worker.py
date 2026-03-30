import os
import time
import numpy as np
import control as ct

def lqr_worker(in_queue, out_queue, cpu_cores_to_use):
    """
    A dedicated worker process for performing CPU-intensive LQR calculations.
    It is pinned to specific CPU cores to avoid interfering with the main simulation.
    """
    # --- Pin this process to the specified CPU cores ---
    try:
        import psutil
        p = psutil.Process(os.getpid())
        p.cpu_affinity(cpu_cores_to_use)
        # Set a lower priority for this process
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        print(f"[LQR Worker] Process pinned to CPU cores: {cpu_cores_to_use} with low priority.")
    except (ImportError, AttributeError):
        pass
    # --- Main Worker Loop ---
    while True:
        try:
            # Wait for a job from the main process
            job = in_queue.get()
            if job is None: # Shutdown signal
                break

            # Unpack the job data
            A, B, Q, R = job['A'], job['B'], job['Q'], job['R']

            # --- Perform the CPU-intensive calculation ---
            start_time = time.perf_counter()
            K, S, E = ct.lqr(A, B, Q, R)
            calc_time = (time.perf_counter() - start_time) * 1000

            # Send the result (the gain matrix K) back to the main process
            out_queue.put({'K': K, 'time': calc_time})

        except np.linalg.LinAlgError:
            # If the solver fails, send back an error signal
            out_queue.put({'error': 'LinAlgError'})
        except Exception as e:
            out_queue.put({'error': str(e)})

    print("[LQR Worker] Shutting down.")
