
import krpc
import csv
import time
import math
from datetime import datetime

conn = krpc.connect(name="Mariner 9 Telemetry")
sc = conn.space_center

filename = datetime.now().strftime("flight_%Y-%m-%d_%H-%M-%S.csv")

with open(filename, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow([
        "UT_s", "MET_s", "Body", "Stage",
        "Altitude_m", "SurfaceSpeed_m_s",
        "OrbitalSpeed_m_s", "Mass_kg", "Thrust_N",
        "LiquidFuel", "Oxidizer", "ElectricCharge",
        "Apoapsis_m", "Periapsis_m", "Inclination_deg",
        "X_m", "Y_m", "Z_m",
        "Vx_m_s", "Vy_m_s", "Vz_m_s"
    ])

    print("Telemetry recording started!")
    print("File:", filename)

    try:
        while True:
            vessel = sc.active_vessel
            orbit = vessel.orbit
            body = orbit.body
            frame = body.non_rotating_reference_frame
            flight = vessel.flight(body.reference_frame)

            position = vessel.position(frame)
            velocity = vessel.velocity(frame)

            writer.writerow([
                sc.ut,
                vessel.met,
                body.name,
                vessel.control.current_stage,
                flight.mean_altitude,
                flight.speed,
                math.hypot(*velocity),
                vessel.mass,
                vessel.thrust,
                vessel.resources.amount("LiquidFuel"),
                vessel.resources.amount("Oxidizer"),
                vessel.resources.amount("ElectricCharge"),
                orbit.apoapsis_altitude,
                orbit.periapsis_altitude,
                math.degrees(orbit.inclination),
                *position,
                *velocity
            ])

            file.flush()

            print(
                f"Time: {vessel.met:.1f} s | "
                f"Altitude: {flight.mean_altitude:.1f} m | "
                f"Speed: {flight.speed:.1f} m/s"
            )

            time.sleep(1)

    except KeyboardInterrupt:
        print("\nTelemetry saved!")

    finally:
        conn.close()
