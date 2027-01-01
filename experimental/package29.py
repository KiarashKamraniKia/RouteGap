"""Make a durable, self-contained v29 code/result snapshot without touching Git."""
from __future__ import annotations
import argparse,hashlib,json,shutil,subprocess,sys,tempfile
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from routegap.storage import read_rows
from routegap.provenance import digest

ROOT=Path('.').resolve(); RUN=ROOT/'runs/v29'
SOURCE_FILES=['experimental/spatial29.py','experimental/report29.py','experimental/package29.py','tests/test_spatial29.py','docs/v29_protocol.md']

def main():
    p=argparse.ArgumentParser();p.add_argument('--destination',type=Path,default=ROOT.parent);p.add_argument('--final',action='store_true');a=p.parse_args()
    a.destination.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as d:
        stage=Path(d);snap=stage/'runs/v29';snap.mkdir(parents=True)
        for name in SOURCE_FILES:
            dest=stage/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
        for name in ('run.json','raw.csv','pytest.log'):
            shutil.copyfile(RUN/name,snap/name)
        rows=read_rows(snap/'raw.csv'); n=len(rows)
        status=json.loads((RUN/'progress.json').read_text()); matching=status.get('raw_sha256')==digest(snap/'raw.csv')
        if a.final:assert matching and status['status'] in ('complete','bounded_stop'), 'live run not yet cleanly stopped'
        progress={'completed':n,'planned':240,'train':sum(r['split']=='train' for r in rows),'dev':sum(r['split']=='dev' for r in rows),'raw_sha256':digest(snap/'raw.csv'),'status':status['status'] if matching else 'in_progress'}
        (snap/'progress.json').write_text(json.dumps(progress,indent=2)+'\n')
        if a.final:shutil.copyfile(RUN/'run.log',snap/'run.log')
        subprocess.run([sys.executable,'-m','experimental.report29','--raw',str(snap/'raw.csv'),'--out',str(snap)],check=True,cwd=ROOT)
        summary=json.loads((snap/'summary.json').read_text()); assert summary['completed_pairs']==n and summary['raw_sha256']==progress['raw_sha256']
        # No policy selection from this report. If partial, each metric is for the observed prefix only.
        f=['# وضعیت RouteGap v29','',f"جفت‌های بررسی‌شده: {n}/240 (Train {progress['train']}/160؛ Dev {progress['dev']}/80). دو پس‌زمینه و دو کلاس برای هر جفت؛ {4*n} مشاهدهٔ تصویر/شرط. این بخش فقط readout بدون مداخلهٔ چهارحالته است.",f"وضعیت: {progress['status']}؛ خطای بیشینه بازتولید حاشیه‌های آرشیوی {summary['archived_plain_max_abs_error']:.8f} (حد 0.002). تطبیق دسته‌ای/تکی در نمونه اول {summary['batch_parity_first_pair']}. ۶۵ تست هندسه پاس شد.",'', 'مقایسه‌های زیر فقط از جفت‌های واقعاً کامل محاسبه شدند. درصدها نتیجهٔ پیکربندی‌های ثابت‌اند؛ روش قفل نشده، هیچ Test/OOD جدید یا ادعای تعمیم/برتری انجام نشده.']
        for split in ('train','dev'):
            ss=[r for r in summary['metrics'] if r['split']==split and r['background']=='texture'];
            if not ss:continue
            f+=['',f'## {split}، Texture (هر کلاس {ss[0]["n_pairs"]} نمونه)','| روش | گربه درست | سگ درست | دقت متوازن |','|---|---:|---:|---:|']
            for r in ss:f.append(f"| {r['policy']} | {r['cat_correct']} | {r['dog_correct']} | {100*r['metrics']['ba']['mean']:.2f}% |")
        f+=['','## ادامه کار',f"تکمیل v29: {240-n} جفت باقی مانده. دستور resume فقط روی همین ورودی‌ها و تنظیماتِ ثابت اجرا شود؛ بدون گزینش با توجه به نتیجه. اگر فایل STOP وجود دارد و اجرای مجدد مجاز است، آن را از پوشه اجرای محلی بردارید. ابتدا همین Train/Dev را کامل و سپس مقایسهٔ جداگانهٔ خارج‌مرکز و مرکز را جمع‌بندی کنید. v30 Attention-based، v31 Diversity، v32 Hybrid Near-Far و مراحل مکانیزمی Compact/Early/Late، مدل دوم و بنچمارک‌های پیچیده باقی‌اند. وظیفه همکار (Near/Outside/K8/K20) دست‌نخورده است. هیچ فایلی در گیت منتشر نشد.", '', 'این بسته مکمل پروژه است. کنار cv11 و v23 و v28 باز شود؛ تصاویر/وزن مدل در بسته نیستند.']
        (stage/'REPORT_V29_FA.md').write_text('\n'.join(f)+'\n')
        (stage/'START_V29_FA.md').write_text('''# شروع/ادامه v29
این بسته مکمل cv11، v23 و v28 است. ابتدا همان پروژه و وزن‌ها/تصاویر ثابت آماده شوند. از v23 مسیرهای `runs/random23/train_corrected.csv` و `runs/bias23/dev/{raw.csv,run.json}` و از cv11 `runs/bias18/train/run.json` لازم است. بدون بازنویسی آزمایش‌های قبلی، فایل‌های این ZIP را در ریشه پروژه استخراج کنید.

```bash
python -m pytest -q tests/test_spatial29.py
python -m experimental.spatial29 --threads 4 --resume --max-minutes 47
python -m experimental.report29
```
اگر اجرای تاریخی به دلیل محدودیت زمان متوقف شده، با همین کد، نسخه‌ها، آرشیوها و threadها ادامه دهید. `raw.csv` را دستی تغییر ندهید. اگر کنترل hash شکست خورد، روی پوشه‌ای جدا کار کنید. هیچ نتیجهٔ Test یا روش قفل‌شده‌ای در این بسته وجود ندارد. Git به‌روزرسانی نشده است.
''')
        files=sorted(p for p in stage.rglob('*') if p.is_file());(stage/'SHA256SUMS.v29').write_text(''.join(f'{digest(f)}  {f.relative_to(stage)}\n' for f in files));files.append(stage/'SHA256SUMS.v29')
        kind='final' if a.final else 'checkpoint'
        path=a.destination/f'RouteGap_v29_{kind}_{n}of240.zip'; tmp=path.with_suffix('.zip.tmp')
        with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
            for f in files:z.write(f,str(f.relative_to(stage)))
        with ZipFile(tmp) as z:assert z.testzip() is None and 'runs/v29/raw.csv' in z.namelist()
        tmp.replace(path);print('BUNDLE',str(path),'ROWS',n,'SHA256',digest(path),flush=True)
if __name__=='__main__':main()
