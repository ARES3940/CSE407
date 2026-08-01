"""
power_model.py — CSE407 Dark Data Lab
Extended power model: idle power, replication factors,
backup overhead, and deprovisioning lag.
"""
import math

PUE         = 1.58
EPSILON     = 0.00065
CARBON      = 0.596

P_IDLE_KW         = 0.003
UNIT_SIZE_GB      = 10.0
P_BACKUP_FRACTION = 0.08

REPLICATION = {"white": 3, "grey": 2, "dark": 2, "cold": 1}
DEPROV_TAU_DAYS = 7.0

def active_units(total_gb):
    return max(1, math.ceil(total_gb / UNIT_SIZE_GB))

def p_idle(total_gb):
    return P_IDLE_KW * active_units(total_gb)

def p_storage(category_sizes_gb):
    return sum(EPSILON * gb * REPLICATION.get(cat, 1)
               for cat, gb in category_sizes_gb.items())

def p_total(category_sizes_gb):
    total_gb = sum(category_sizes_gb.values())
    p_prop   = p_storage(category_sizes_gb)
    return PUE * (p_prop + p_idle(total_gb) + P_BACKUP_FRACTION * p_prop)

def cf_penalty(dark_gb):
    return PUE * EPSILON * dark_gb * REPLICATION["dark"] * CARBON

def cf_saved_with_lag(cf_theoretical, days_elapsed):
    return cf_theoretical * (1 - math.exp(-days_elapsed / DEPROV_TAU_DAYS))

def annual(cf_per_hr):
    return cf_per_hr * 8760

if __name__ == "__main__":
    sizes = {"white": 5.0, "grey": 6.5, "dark": 13.5, "cold": 0.0}
    print(f"Total power (extended model) : {p_total(sizes):.4f} kW")
    print(f"CF penalty (dark, replicated): {cf_penalty(13.5):.6f} kg CO2/hr")
    print(f"Annual CF penalty            : {annual(cf_penalty(13.5)):.4f} kg/yr")
    print(f"CF saved day-0  (instant)    : {cf_saved_with_lag(cf_penalty(5.0), 0):.6f}")
    print(f"CF saved day-7              : {cf_saved_with_lag(cf_penalty(5.0), 7):.6f}")
    print(f"CF saved day-30             : {cf_saved_with_lag(cf_penalty(5.0), 30):.6f}")
