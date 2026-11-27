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
                plant = row["PLANT_ID"].strip()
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
                plant,inverter = row["PLANT_ID"].strip() , row["SOURCE_KEY"].strip()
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
if __name__ == "__main__":
        process_solar_data(
            BASE / "data/raw/Plant_1_Generation_Data.csv",
            BASE / "data/raw/Plant_1_Weather_Sensor_Data.csv",
            BASE / "data/processed",
    )
                
                
                
                

        





                                         
