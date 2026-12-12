"""NOAA solar position algorithm (accurate to ~0.01 deg for this era)."""
import numpy as np
from datetime import datetime, timezone

LAT = -(79 + 46/60)   # Union Glacier Camp, as printed on the poster
LON = -(82 + 52/60)

def julian_day(dt):
    return dt.replace(tzinfo=timezone.utc).timestamp()/86400.0 + 2440587.5

def sun_altaz(dt_utc, lat=LAT, lon=LON):
    jd = julian_day(dt_utc); T = (jd - 2451545.0)/36525.0
    L0 = (280.46646 + T*(36000.76983 + T*0.0003032)) % 360
    M = 357.52911 + T*(35999.05029 - 0.0001537*T)
    e = 0.016708634 - T*(0.000042037 + 0.0000001267*T)
    Mr = np.radians(M)
    C = (np.sin(Mr)*(1.914602 - T*(0.004817 + 0.000014*T)) + np.sin(2*Mr)*(0.019993 - 0.000101*T)
         + np.sin(3*Mr)*0.000289)
    true_long = L0 + C
    omega = 125.04 - 1934.136*T
    lam = true_long - 0.00569 - 0.00478*np.sin(np.radians(omega))
    eps0 = 23 + (26 + (21.448 - T*(46.815 + T*(0.00059 - T*0.001813)))/60)/60
    eps = eps0 + 0.00256*np.cos(np.radians(omega))
    decl = np.degrees(np.arcsin(np.sin(np.radians(eps))*np.sin(np.radians(lam))))
    y = np.tan(np.radians(eps/2))**2
    L0r = np.radians(L0)
    eqtime = 4*np.degrees(y*np.sin(2*L0r) - 2*e*np.sin(Mr) + 4*e*y*np.sin(Mr)*np.cos(2*L0r)
                          - 0.5*y*y*np.sin(4*L0r) - 1.25*e*e*np.sin(2*Mr))  # minutes
    minutes = dt_utc.hour*60 + dt_utc.minute + dt_utc.second/60
    tst = (minutes + eqtime + 4*lon) % 1440
    ha = tst/4 - 180
    latr, dr, har = np.radians(lat), np.radians(decl), np.radians(ha)
    cosz = np.sin(latr)*np.sin(dr) + np.cos(latr)*np.cos(dr)*np.cos(har)
    zen = np.degrees(np.arccos(np.clip(cosz, -1, 1)))
    alt = 90 - zen
    az = (np.degrees(np.arctan2(np.sin(har), np.cos(har)*np.sin(latr) - np.tan(dr)*np.cos(latr))) + 180) % 360
    # atmospheric refraction (Bennett), standard conditions
    refr = 1.02/np.tan(np.radians(alt + 10.3/(alt + 5.11)))/60
    return alt, alt + refr, az, decl, eqtime

def airmass(app_alt_deg):
    """Kasten & Young (1989) relative optical air mass."""
    h = np.asarray(app_alt_deg, float)
    return 1.0/(np.sin(np.radians(h)) + 0.50572*(h + 6.07995)**-1.6364)
