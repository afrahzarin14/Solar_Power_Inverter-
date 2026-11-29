import csv
import math
from collections import defaultdict
from datetime import datetime , timedelta
from pathlib import Path

BASE =Path(__file__).resolve().parent.parent
STEP = timedelta(minutes=15)
COLUMNS = ["DATE_TIME","PLANT_ID","SOURCE_KEY","DC_POWER","AC_POWER","DAILY_YIELD","TOTAL_YIELD",
           "IRRADIATION","MODULE_TEMPERATURE","AMBIENT_TEMPERATURE"]

def number(row,name,nonnegative = False):
    value = float(row[name])
    if not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError(f"Invalid {name} reading")
    return value

def process_solar_data(generation_path,weather_path,output_dir):
    weather_data,timestamps = {}, defaultdict(set)
    valid_rows, faults = [], []
    total = valid =0

    with open(weather_path , newline="" , encoding ="utf-8") as file:
        for line,row in enumerate(csv.DictReader(file),start=2):
            try:
                date = datetime.strptime(row["DATE_TIME"] ,"%Y-%m-%d %H:%M:%S")
                plant = (row.get("PLANT_ID") or "").strip()
                if not plant:
                    raise ValueError("Missing plant ID")
                weather_data[(plant,date)] = {"IRRADIATION": number(row,"IRRADIATION",True),
                                              "MODULE_TEMPERATURE": number(row,"MODULE_TEMPERATURE"),
                                              "AMBIENT_TEMPERATURE":number(row,"AMBIENT_TEMPERATURE")}

            except(ValueError,KeyError,TypeError) as error:
                faults.append(f"Weather row{line}: {error}")

    with open(generation_path,newline="",encoding="utf-8") as file:
        for line , row in enumerate(csv.DictReader(file),start=2):
            total +=1
            try:
                date = datetime.strptime(row["DATE_TIME"],"%d-%m-%Y %H:%M")
                plant = (row.get("PLANT_ID") or "").strip()
                inverter = (row.get("SOURCE_KEY") or "").strip()
                if not plant or not inverter:
                    raise ValueError("Missing plant or inverter ID")
                timestamps[(plant,inverter)].add(date)

                dc = number(row,"DC_POWER")
                ac = number(row,"AC_POWER")
                daily = number(row,"DAILY_YIELD",True)
                cumulative= number(row,"TOTAL_YIELD",True)
                weather = weather_data.get((plant,date))
                irradiation = None if weather is None else weather["IRRADIATION"]

                if dc<0 and irradiation ==0:
                    reason ="Night-time negative DC power"
                elif dc <0 or ac <0 :
                    reason ="Negative power"
                elif weather is None:
                    reason ="Missing weather data"
                else:
                    reason=None

                if reason:
                    faults.append(f"Row{line}:{reason},Inverter:{inverter},Date:{date}")
                    continue

                valid +=1
                valid_rows.append({
                    "DATE_TIME": date.strftime("%Y-%m-%d %H:%M:%S"),
                    "PLANT_ID": plant, "SOURCE_KEY":inverter,
                    "DC_POWER":dc, "AC_POWER":ac,
                    "DAILY_YIELD": daily, "TOTAL_YIELD": cumulative,
                    **weather,
                })

            except(ValueError,KeyError,TypeError) as error:
                faults.append(
                    f"Row {line}: {error}, Inverter: {row.get('SOURCE_KEY','Unknow')}"
                )

    output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    audit_path = output_dir/"solar_inverter_audit.log"
    with open(audit_path, "w", encoding="utf-8") as file:
        file.write("SOLAR INVERTER Q1 AUDIT LOG\n")
        file.write(f"Generation records checked: {total}\n")
        file.write(f"Valid generation records: {valid}\n")
        file.write(f"Total faults logged: {len(faults)}\n\n")
        file.write("\n".join(faults) + ("\n" if faults else ""))

    print("Weather timestamps loaded:",len(weather_data))
    print("Generation records checked:",total)
    print("Valid genertaion records:",valid)
    print("Inverters identified:",len(timestamps))
    print("Total faults logged:",len(faults))
    print("Audit file saved:",audit_path)

    return{"weather":weather_data,"timestamps":timestamps,
           "valid_rows": valid_rows, "faults":faults,
           "total": total, "valid": valid,
           }

def complete_q2(state, output_dir):
    valid_rows= state["valid_rows"]

    clean = [row for row in valid_rows if row["IRRADIATION"] >0]
    print("Q2 clean daylight records:",len(clean))
    missing_count=0
    gap_count =0
    unverified_count=0

    for(plant,inverter),readings in state["timestamps"].items():
        times = sorted(readings)
        for before,after in zip (times,times[1:]):
            if after-before >STEP:
                gap_count+= 1
                missing_time =before +STEP
                while missing_time < after:
                    weather = state["weather"].get((plant,missing_time))

                    if weather is None:
                        unverified_count+=1
                    elif weather ["IRRADIATION"]>0:
                        missing_count +=1
                        state["faults"].append(
                            f"Inverter {inverter}: Missing daylight reading at {missing_time}")

                    missing_time += STEP
    print("Timestamp gaps detected:",gap_count)
    print("Missing 15-minute intervals:",missing_count)
    print("Intervals without weater evidence :",unverified_count)

    zero_output =[]
    for row in clean:
        if row["AC_POWER"]==0:
            zero_output.append(row)
    print("Zero-output daylight readings:",len(zero_output))
    zero_by_inverter = defaultdict(list)

    for row in zero_output:
        key =(row["PLANT_ID"],row["SOURCE_KEY"])
        date = datetime.strptime(row["DATE_TIME"], "%Y-%m-%d %H:%M:%S")
        zero_by_inverter[key].append(date)

    zero_periods =[]
    for (plant,inverter),times in zero_by_inverter.items():
        times.sort()
        start = previous = times[0]
        count = 1
        for current in times[1:]:
            if current - previous ==STEP:
                count +=1
            else:
                if count>=3:
                    zero_periods.append((plant,inverter,start,previous,count))
                start,count = current,1
            previous=current

        if count>=3:

                zero_periods.append((plant,inverter,start,previous,count))
    for plant,inverter,start,end,count in zero_periods:
        state["faults"].append(f"Inverter{inverter}: Continuous zero AC output"
                               f"from {start} to {end}, Consecutive readings:{count}")
    print("Continuous zero-output periods:", len(zero_periods))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir /"clean_solar_power.csv"
    with open(csv_path ,"w", newline ="", encoding ="utf-8") as file:
        writer = csv.DictWriter(file,fieldnames =COLUMNS)
        writer.writeheader()
        writer.writerows(clean)
    print("Clean CSV saved:",csv_path)
    print("Records exported :", len(clean))

    audit_path = output_dir /"solar_inverter_audit.log"
    with open(audit_path ,"w", encoding ="utf-8") as file:
        file.write("SOLAR INVERTER Q1-Q2 AUDIT LOG\n")
        file.write(f"Generation records checked: {state['total']}\n")
        file.write(f"Valid generation records: {state['valid']}\n")
        file.write(f"Clean daylight records: {len(clean)}\n")
        file.write(f"Missing daylight intervals: {missing_count}\n")
        file.write(f"Intervals without weather evidence: {unverified_count}\n")
        file.write(f"Zero-output daylight readings: {len(zero_output)}\n")
        file.write(f"Continuous zero-output periods: {len(zero_periods)}\n")
        file.write(f"Total faults logged: {len(state['faults'])}\n\n")
        for fault in state["faults"]:
            file.write(fault +"\n")

    print("Q1-Q2 total audit audit entries :", len(state["faults"]))
    print("Updated audit file:",audit_path)

    with open(csv_path,"r" , newline="", encoding="utf-8")as file:
        reader= csv.DictReader(file)
        headers_ok = reader.fieldnames ==COLUMNS
        exported_rows = sum(1 for row in reader)

    print("\n Q2 Final Verification")
    print("Exported CSV rows:",exported_rows)
    print("Expected rows:", len(clean))

    if headers_ok and exported_rows == len(clean):
        print("CSV verification : PASSED")
    else:
        print("CSV verification: FAILED")
        raise ValueError("Clean CSV verifcation failed")


class SolarInverterDiagnostics:

    # Plant 1 and Plant 2 have approximately 10x different AC/DC ratios.
    # The Plant 1 scaling factor is inferred, not officially verified.
    
    def __init__(self, dc_scale_factor=1.0):
        if not math.isfinite(dc_scale_factor) or dc_scale_factor <= 0:
            raise ValueError("DC scale factor must be positive")
        self.dc_scale_factor = dc_scale_factor
        self._records = []
        self._faults = []

    def load_from_csv(self,file_path):
        with open(file_path,"r", newline="",encoding="utf-8") as file:
            reader = csv.DictReader(file)
            self._records=list(reader)
        self._faults=[]
        return len(self._records)

    def detect_inverter_faults(self,min_efficiency =0.88):
        if min_efficiency <=0:
            raise ValueError("Minimum efficiency must be positive")
        self._faults =[]
        for row in self._records:
            dc= float(row["DC_POWER"])
            ac= float(row["AC_POWER"])
            if not math.isfinite(dc) or not math.isfinite(ac):
                continue
            if dc<=0:
                continue
            efficiency = ac / (dc/ self.dc_scale_factor)
            if efficiency<min_efficiency:
                self._faults.append({"inverter":row["SOURCE_KEY"],"efficiency":round(efficiency,4)})
        return self._faults

    def summary_report(self):
        inverters = {row["SOURCE_KEY"] for row in self._records}
        summary = {
            "Total records": len(self._records),
            "Inverters": len(inverters),
            "Readings below threshold": len(self._faults)}
        return summary


if __name__ == "__main__":
        state = process_solar_data(
            BASE /"data/raw/Plant_1_Generation_Data.csv",
            BASE /"data/raw/Plant_1_Weather_Sensor_Data.csv",
            BASE /"data/processed",)
        complete_q2(state,BASE /"data/processed")
