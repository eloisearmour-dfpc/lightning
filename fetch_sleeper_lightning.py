strike_dt = file_start + timedelta(seconds=float(t_first[i]))
                        age_hrs = round((now - strike_dt).total_seconds() / 3600.0, 1)
                        if age_hrs <= 12.0:
                            age_window = "0-12h"
                        elif age_hrs <= 24.0:
                            age_window = "12-24h"
                        elif age_hrs <= 48.0:
                            age_window = "24-48h"
                        else:
                            age_window = "48-72h"

                        rows.append({
