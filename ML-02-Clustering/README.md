# EEG Clustering for Behavioral Signal Pattern Exploration

โครงงานนี้ศึกษาการจัดกลุ่มข้อมูลคลื่นไฟฟ้าสมอง (Electroencephalography: EEG) ด้วย **K-Means Clustering** ซึ่งเป็นการเรียนรู้แบบไม่มีผู้สอน (Unsupervised Learning) เพื่อค้นหารูปแบบของสัญญาณที่มีลักษณะใกล้เคียงกัน

> **ข้อจำกัดสำคัญ:** ไฟล์ `features_raw.csv` ที่ใช้ในการทดลองมีเฉพาะค่าตัวเลขจากช่องสัญญาณ EEG จำนวน 32 ช่อง ไม่มีคอลัมน์กำกับอารมณ์หรือระดับความเครียด ดังนั้นผลการจัดกลุ่มอธิบายได้เพียง “กลุ่มรูปแบบสัญญาณ” ไม่สามารถสรุปว่าเป็นกลุ่มเครียด/ไม่เครียด หรืออารมณ์ใดโดยตรง และไม่ใช่เครื่องมือวินิจฉัยทางการแพทย์

## 1. วัตถุประสงค์
- ศึกษาการทำงานของ K-Means กับข้อมูล EEG หลายช่องสัญญาณ
- เตรียมข้อมูลและปรับสเกลเพื่อให้แต่ละช่องมีน้ำหนักเหมาะสม
- ทดลองจำนวนกลุ่มหลายค่าและประเมินคุณภาพการจัดกลุ่ม
- แสดงผลด้วยกราฟและบันทึกผลเพื่อให้ตรวจสอบซ้ำได้

## 2. แหล่งข้อมูลและข้อมูลนำเข้า
- Kaggle: [EEG Dataset – samnikolas](https://www.kaggle.com/datasets/samnikolas/eeg-dataset)
- Kaggle (แหล่งข้อมูลเสริมสำหรับการต่อยอดเมื่อมี label): [EEG Emotion & Stress Recognition Dataset – freshersstaff](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset)
- ตัวอย่างแนวทางการเรียนรู้ Clustering: [ML-02-Clustering](https://github.com/aproot-en/Machine-Learning/tree/main/ML-02-Clustering)
- ไฟล์ที่นำมาทดลองจริงใน repository นี้: `data/features_raw.csv` (ไฟล์ที่ผู้จัดทำแนบมา)

ผลตรวจสอบไฟล์จริง:
- จำนวนข้อมูล: **8,064 แถว**
- จำนวนช่อง EEG หลังลบคอลัมน์ว่าง: **32 ช่อง**
- คอลัมน์ `Unnamed: 32` ว่างทั้งหมด จึงตัดออก
- ไม่พบค่าว่างใน 32 ช่อง EEG หลังตัดคอลัมน์ว่าง
- ข้อมูลที่ใช้เป็นตัวเลขแบบตาราง ไม่ได้มีข้อมูลป้ายกำกับอารมณ์/ความเครียด

## 3. หลักการทำงาน
K-Means เริ่มจากกำหนดจำนวนกลุ่ม K จากนั้นเลือกจุดศูนย์กลางกลุ่ม (centroid) และวนซ้ำ 2 ขั้นตอน:
1. Assignment: จัดแต่ละตัวอย่างให้อยู่ในกลุ่มที่มี centroid ใกล้ที่สุด โดยใช้ระยะทาง Euclidean
2. Update: คำนวณ centroid ใหม่จากค่าเฉลี่ยของสมาชิกในแต่ละกลุ่ม
ทำซ้ำจน centroid เปลี่ยนแปลงน้อยหรือครบเงื่อนไขหยุด

## 4. ขั้นตอนเตรียมข้อมูล
1. อ่านไฟล์ CSV ด้วย Pandas
2. ลบคอลัมน์ที่ว่างทั้งหมด
3. เลือกเฉพาะตัวแปรตัวเลข และแทนค่าอนันต์ด้วยค่าว่าง
4. เติมค่าว่างด้วยค่ามัธยฐานของแต่ละช่อง (กรณีมีค่าว่าง)
5. ใช้ `StandardScaler` ทำมาตรฐานข้อมูล (ค่าเฉลี่ยใกล้ 0 และส่วนเบี่ยงเบนมาตรฐานใกล้ 1)
6. ใช้ข้อมูลที่ปรับสเกลแล้วเข้าสู่ K-Means

## 5. กระบวนการเรียนรู้และการประเมินผล
ทดลอง K ตั้งแต่ 2 ถึง 6 โดยกำหนด `random_state=42` และ `n_init=10` เพื่อให้ทำซ้ำได้ จากนั้นเลือก K ที่มี Silhouette Score สูงสุดในช่วงที่ทดลอง

ตัวชี้วัด:
- **Inertia:** ผลรวมระยะทางกำลังสองจากจุดข้อมูลถึง centroid ยิ่งต่ำยิ่งดี แต่ลดลงตาม K ที่เพิ่มขึ้น จึงใช้ดูจุดหักศอก (Elbow)
- **Silhouette Score:** อยู่ระหว่าง -1 ถึง 1 ค่ายิ่งสูงโดยทั่วไปหมายถึงกลุ่มแยกจากกันได้ดี
- **Davies–Bouldin Index:** ค่ายิ่งต่ำโดยทั่วไปหมายถึงกลุ่มกระชับและแยกจากกันดี
- **Calinski–Harabasz Index:** ค่ายิ่งสูงโดยทั่วไปหมายถึงการแยกกลุ่มดี

ผลการทดลองจากไฟล์ที่แนบมา:
- K ที่เลือกจาก Silhouette สูงสุดในช่วงที่ทดสอบ: **3**
- Silhouette Score: **0.5536**
- Davies–Bouldin Index: **0.8051**
- Calinski–Harabasz Index: **2419.03**
- จำนวนสมาชิกแต่ละกลุ่ม: `{0: 320, 1: 7464, 2: 280}`

ค่าตัวชี้วัดเป็นผลจากการทดลองกับไฟล์ที่แนบมา ไม่ใช่ค่ามาตรฐานสากล และการเลือก K ด้วย Silhouette เป็นเกณฑ์เชิงปฏิบัติที่ควรพิจารณาร่วมกับกราฟ Elbow และความหมายของข้อมูล

## 6. ผังงาน
![EEG clustering workflow](results/figures/workflow.png)

## 7. ผลการทดลองและกราฟ
### 7.1 Elbow Method
![Elbow](results/figures/elbow_method.png)

### 7.2 Silhouette Score
![Silhouette](results/figures/silhouette_score.png)

### 7.3 การกระจายตัวอย่างใน PCA 2 มิติ
![PCA clusters](results/figures/pca_clusters.png)

### 7.4 จำนวนตัวอย่างในแต่ละกลุ่ม
![Cluster distribution](results/figures/cluster_distribution.png)

### 7.5 ค่าเฉลี่ยของแต่ละช่อง EEG แยกตามกลุ่ม
![Channel heatmap](results/figures/channel_heatmap.png)

PCA ใช้ลดมิติลงเหลือ 2 มิติเพื่อช่วยแสดงภาพเท่านั้น การฝึก K-Means ทำบนข้อมูล 32 ช่องที่ผ่าน StandardScaler ไม่ได้ฝึกบน PCA 2 มิติ

## 8. การแปลผลและข้อจำกัด
กลุ่มที่ได้สะท้อนความคล้ายกันของค่าช่อง EEG ในเชิงตัวเลข สามารถตรวจสอบความแตกต่างของค่าเฉลี่ยแต่ละช่องจาก heatmap และดูการแยกกลุ่มจาก PCA scatter plot อย่างไรก็ตาม:
- ไม่มี label อารมณ์/ความเครียดในไฟล์ที่ใช้ จึงไม่สามารถตั้งชื่อกลุ่มเป็นอารมณ์หรือระดับความเครียดได้
- ไม่มีข้อมูล sampling rate, เวลา, ผู้เข้าร่วม, session หรือการแบ่ง epoch ในไฟล์ CSV ที่แนบมา จึงไม่สามารถทำ band-pass filtering หรือ frequency-band feature extraction อย่างถูกต้องจากไฟล์นี้เพียงอย่างเดียว
- ควรตรวจสอบแหล่งที่มาและโครงสร้างไฟล์ต้นฉบับของ Kaggle ก่อนนำข้อมูลอื่นมารวมกัน
- หากต้องการประเมินการรู้จำอารมณ์/ความเครียด ต้องใช้ชุดข้อมูลที่มี label และแยก train/test ตามผู้เข้าร่วมหรือ session เพื่อลด data leakage
- ผลลัพธ์นี้เป็นการสำรวจข้อมูล ไม่ใช่ข้อสรุปทางคลินิก

## 9. วิธีติดตั้งและใช้งาน
ต้องมี Python 3.10 ขึ้นไป

```bash
# 1) สร้าง virtual environment (แนะนำ)
python -m venv .venv

# Windows
.venv\\Scripts\\activate

# macOS / Linux
source .venv/bin/activate

# 2) ติดตั้ง dependencies
pip install -r requirements.txt

# 3) รันจากโฟลเดอร์หลักของ repository
python src/run_clustering.py --input data/features_raw.csv --output results
```

ปรับช่วงจำนวนกลุ่มได้ เช่น:
```bash
python src/run_clustering.py --k-min 2 --k-max 8
```

## 10. ไฟล์ผลลัพธ์
- `results/clustered_eeg.csv` — ข้อมูลเดิมพร้อมหมายเลขกลุ่ม
- `results/cluster_metrics.csv` — ค่า Inertia, Silhouette, Davies–Bouldin และ Calinski–Harabasz
- `results/cluster_channel_means.csv` — ค่าเฉลี่ยของแต่ละช่องแยกตามกลุ่ม
- `results/figures/` — กราฟทั้งหมด

## 11. โครงสร้าง Repository
```text
eeg-clustering/
├── data/
│   └── features_raw.csv
├── src/
│   └── run_clustering.py
├── results/
│   ├── clustered_eeg.csv
│   ├── cluster_metrics.csv
│   ├── cluster_channel_means.csv
│   └── figures/
├── README.md
└── requirements.txt
```

## 12. สรุป
การทดลองนี้นำข้อมูล EEG 32 ช่อง จำนวน 8,064 ตัวอย่าง มาปรับสเกลและจัดกลุ่มด้วย K-Means โดยทดลอง K=2–6 และเลือก K=3 จาก Silhouette Score ที่สูงสุดในช่วงทดลอง ผลที่ได้ช่วยสำรวจรูปแบบสัญญาณที่มีความคล้ายกัน พร้อมกราฟประกอบและไฟล์ CSV สำหรับตรวจสอบต่อไป แต่ยังไม่สามารถระบุพฤติกรรม อารมณ์ หรือความเครียดได้โดยตรง เนื่องจากไฟล์ที่ใช้ไม่มี label กำกับ

## References
1. Nikolas, *EEG Dataset*, Kaggle: https://www.kaggle.com/datasets/samnikolas/eeg-dataset
2. *EEG Emotion & Stress Recognition Dataset*, Kaggle: https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset
3. aproot-en, *Machine-Learning / ML-02-Clustering*, GitHub: https://github.com/aproot-en/Machine-Learning/tree/main/ML-02-Clustering
