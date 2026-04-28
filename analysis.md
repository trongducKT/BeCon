# Phan tich LCMORL - thuat toan de xuat

Nguon so lieu: `result_experiments.md`. LCMORL duoc xem la thuat toan de xuat; cac baseline gom COLA, Q-Pensieve va C-MORL.

## 1. Ket luan nhanh

LCMORL co loi the ro tren nhom chi so chat luong feasible Pareto front:

- LCMORL dung dau `Feasible HV` tren 9/11 dataset trong bang main results.
- LCMORL dung dau `Feasible UT` tren 9/11 dataset.
- So voi baseline tot nhat tren tung dataset, LCMORL co trung binh cai thien `Feasible HV` khoang 72.9%; median khoang 36.9%. Con so trung binh bi keo manh boi MO-Hopper-2d, nen median dang tin cay hon.
- LCMORL khong luon co `Feasible front` lon nhat: dung dau hoac hoa tren 7/11 dataset. Dieu nay cho thay thuat toan toi uu chat luong front tot hon la chi toi da so diem front.
- LCMORL khong phai phuong phap co `Mean cost` thap nhat. C-MORL thuong co cost rat thap nhung HV/UT gan nhu sup do. Vi vay voi bai toan nay, cost thap don le khong du; can front vua tot vua feasible.

Diem manh lon nhat cua LCMORL la o cac moi truong co do phuc tap cao hoac nhieu muc tieu: MO-Ant-3d, MO-Ant-4d, MO-Ant-5d, MO-HalfCheetah-5d, Building-9d. Diem yeu ro nhat la MO-Swimmer-2d va MO-Walker2d-3d, noi baseline khac van co HV/UT cao hon.

## 2. LCMORL dang de xuat dieu gi?

LCMORL khong chi la SAC/MORL co preference vector. No them cac thanh phan de xu ly bai toan online constrained MORL:

1. Belief-conditioned control: dung lich su ngan de uoc luong latent intent/context cua nguoi dung.
2. Preference va budget fusion: tron preference/budget quan sat voi preference/budget suy dien tu belief.
3. Feasibility-aware optimization: hoc cost/constraint, dung budget va Lagrange penalty de giu hanh vi feasible.
4. Distributional critics: Q-value theo tung muc tieu duoc hoc theo phan phoi atom.
5. Active probing: khi belief bat dinh, actor duoc thuong them neu hanh dong giup giam bat dinh context.
6. Preference coverage curriculum: lay mau preference theo vung chua duoc khai thac tot.
7. Cac tuy chon on dinh hoa: prioritized replay, PCGrad, latent dynamics, contrastive temporal loss.

## 3. Anh xa thanh phan voi code

| Thanh phan | Code chinh | Vai tro |
| ---------- | ---------- | ------- |
| CLI/config cua thuat toan | `LCMORL/main.py:17-99`, `LCMORL/main.py:104-179` | Khai bao cac tham so `history_length`, `belief_encoder`, `intent_mix`, `disable_feasibility`, `active_query_coef`, `cvar_alpha`, curriculum. |
| Trainer config | `LCMORL/trainer.py:61-137` | Luu toan bo hyperparameter cho training/evaluation. |
| Replay buffer co budget/history | `LCMORL/data.py:183-306` | Moi transition luu `preferences`, `constraints`, `budgets`, `histories`, `history_lengths`, va priority. |
| Trich xuat cost/constraint | `LCMORL/data.py:153-171` | Lay cost tu `info`, reward index, hoac fallback `action_cost_coef * mean(action^2)`. |
| Lich su context | `LCMORL/trainer.py:393-436`, `LCMORL/trainer.py:1209-1246` | Tao feature lich su gom state, action, reward vector, preference, constraint, budget. |
| Latent state/dynamics | `LCMORL/models.py:34-85`, `LCMORL/trainer.py:1298-1305` | Encode state, du doan latent ke tiep, them contrastive temporal loss. |
| Belief encoder | `LCMORL/models.py:198-317` | Ho tro GRU/MLP/TCN/Transformer; tra ve belief sample, mean, logvar, uncertainty. |
| Actor/critic/context heads | `LCMORL/models.py:327-432` | Tao policy head, twin distributional Q heads, constraint head, Lagrange head, preference/budget decoder. |
| Preference-budget fusion | `LCMORL/trainer.py:618-707` | Dung uncertainty de tinh `adaptive_mix`, sau do tao `fused_preferences` va `fused_budgets`. |
| Policy/critic call | `LCMORL/models.py:514-574` | Critic nhan latent, action, preference, budget, intent; actor sinh action co mask. |
| Distributional constraint + CVaR | `LCMORL/models.py:592-660`, `LCMORL/trainer.py:1151-1173` | Hoc phan phoi cost va tinh expected cost/CVaR. |
| Actor constraint penalty | `LCMORL/trainer.py:1411-1467` | Actor bi phat khi predicted cost vuot budget; Lagrange head hoc he so phat. |
| Active probing | `LCMORL/models.py:492-505`, `LCMORL/trainer.py:1337-1347`, `LCMORL/trainer.py:1430-1441` | Hoc probe target dua tren giam uncertainty va them probing bonus vao actor. |
| PCGrad | `LCMORL/trainer.py:1182-1207`, `LCMORL/trainer.py:1378-1383` | Giam xung dot gradient giua critic loss va regularizer loss khi bat `use_pcgrad`. |
| Preference curriculum | `LCMORL/curriculum.py:11-92`, `LCMORL/trainer.py:528-537`, `LCMORL/trainer.py:1264-1267` | UCB tren preference simplex de uu tien vung chua duoc phu tot. |
| Evaluation feasible front | `LCMORL/trainer.py:1516-1589`, `LCMORL/metrics.py:13-96` | Tinh Pareto front, feasible front, HV, UT, ED, mean cost, violation rate. |

## 4. Phan tich main results

### 4.1 Diem tot

LCMORL co HV/UT cao va on dinh tren phan lon dataset:

- MO-Ant-2d: LCMORL dat HV `7.683e+06`, cao hon COLA `6.768e+06` va Q-Pensieve `5.441e+06`.
- MO-Hopper-2d: LCMORL dat HV `1.289e+07`, trong khi Q-Pensieve chi `2.548e+06` va COLA latest feasible HV bang `0.0000`.
- MO-Humanoid: LCMORL dat HV `2.037e+07`, cao hon Q-Pensieve `1.260e+07` va COLA `8.978e+06`.
- MO-Ant-4d: LCMORL dat HV `4.904e+14`, gan gap doi baseline tot nhat.
- MO-HalfCheetah-5d: LCMORL dat HV `1.141e+17`, vuot xa COLA `3.878e+16` va Q-Pensieve `1.735e+16`.
- Building-9d: LCMORL van cao nhat HV va UT, cho thay co kha nang scale len nhieu objective.

Dien giai: belief-conditioned preference/budget fusion va feasibility-aware training giup LCMORL khong chi toi uu mot diem scalarized return, ma tim duoc feasible front co chat luong cao hon.

### 4.2 Diem te / han che

LCMORL thua tren mot so truong hop:

- MO-Swimmer-2d: Q-Pensieve co HV `15633.6274`, COLA `8465.1203`, LCMORL chi `6711.0049`. Day la dau hieu overhead belief/constraint co the khong dang gia voi moi truong nho, reward scale thap.
- MO-Walker2d-3d: COLA dat HV `6.130e+09`, LCMORL `5.599e+09`; UT cua COLA cung nho hon nhung van nhinh hon LCMORL.
- Feasible front size khong luon lon: MO-Hopper-2d Q-Pensieve co front 53 trong khi LCMORL 12; MO-Ant-4d Q-Pensieve 41 trong khi LCMORL 28; Building-9d COLA 32 trong khi LCMORL 21.
- Mean cost cua LCMORL khong thap nhat. Trong nhieu dataset C-MORL co cost cuc thap, nhung do no hy sinh reward/front nen khong nen xem cost thap la thanh cong doc lap.

## 5. Phan tich ablation thanh phan LCMORL

Ablation `main_results/comparison_runs/ablation/lcmorl` chay cac bien the `belief_feasible`, `observed_only`, `no_history_belief`, `no_feasibility`. Cac ket qua nay nen doc nhu phan tich thanh phan, khong so truc tiep voi main table vi so step va setup co the khac.

### 5.1 Belief + feasibility co ich nhung khong luon ap dao

`belief_feasible` la bien the gan voi thuat toan day du. No tot nhat tren:

- MO-Ant-2d: HV va UT cao nhat trong cac bien the.
- MO-Ant-3d: HV `7.377e+09`, UT `1823.9502`, cao nhat trong ablation.

Nhung co dataset ma bien the bo bot thanh phan lai cao hon:

- MO-Hopper-2d: `no_history_belief` co HV/UT cao nhat.
- MO-Ant-4d va MO-Ant-5d: `observed_only` cao hon `belief_feasible`.
- MO-HalfCheetah-5d: `no_feasibility` cao nhat HV/UT.

Dien giai: belief va feasibility la y tuong dung, nhung gating/mix va cost penalty chua duoc hieu chinh tot cho moi environment. Khi belief bi nhieu hoac cost head chua calibrated, viec dung inferred context co the lam policy roi khoi preference quan sat.

### 5.2 Feasibility module can duoc hieu chinh lai

Bang ablation cho thay `no_feasibility` co the tot hon tren MO-HalfCheetah-2d va MO-HalfCheetah-5d, nhung that bai nang tren MO-Hopper-2d voi feasible HV bang `0.0000`. Dieu nay cho thay:

- O moi truong co cost de vuot budget nhu Hopper, feasibility module la bat buoc.
- O mot so moi truong khac, penalty co the qua bao thu hoac cost model khong can thiet, lam giam khai thac reward.

Luu y quan trong trong code: model co `cvar_constraint` (`LCMORL/models.py:605-656`), nhung actor penalty hien dung `predicted_actor_costs` expected cost o `LCMORL/trainer.py:1419-1422`, con `predicted_actor_costs_cvar` chi duoc tinh de log. Neu muc tieu la safety conservative, nen cho phep dung CVaR trong actor penalty thay vi chi expected cost.

### 5.3 History length khong co mot gia tri toi uu chung

Sensitivity cho thay:

- MO-HalfCheetah-2d: HV tot nhat o history length 8.
- MO-Ant-4d: HV/UT tot nhat o history length 0.
- MO-HalfCheetah-5d: HV/UT tot nhat o history length 2.

Dien giai: lich su dai giup khi preference/context co mau thoi gian ro, nhung co the dua nhieu transition cu vao belief khi dynamics thay doi nhanh. Code hien dung window co do dai co dinh (`LCMORL/trainer.py:419-436`), nen chua co co che chon memory horizon theo uncertainty.

### 5.4 Intent mix rat nhay

Sensitivity `intent_mix`:

- MO-HalfCheetah-5d tot nhat o `0.5`; `1.0` lam HV ve `0.0000` du feasible front size van 94.
- MO-Ant-4d tot nhat HV/UT o `1.0`.
- MO-HalfCheetah-2d HV tot nhat o `0.75`, UT tot nhat o `0.0`.

Dien giai: over-trust belief co the pha front o mot so environment, nhung under-use belief lai lam mat loi the context o environment khac. Hien tai `_intent_context` dung cong thuc `adaptive_mix = intent_mix * exp(-uncertainty)` (`LCMORL/trainer.py:659-680`). Day la heuristic tot nhung chua duoc calibrated theo dataset.

### 5.5 Preference drift

Preference drift tot nhat khac nhau theo dataset:

- MO-HalfCheetah-2d: HV tot nhat o drift 0.2; UT tot nhat o 0.1.
- MO-Ant-4d: HV/UT tot nhat o drift 0.2.
- MO-HalfCheetah-5d: HV/UT tot nhat o drift 0.4.

Dien giai: LCMORL huong toi online preference drift, nhung muc drift training/eval can phu hop voi moi truong. Drift qua nho co the khong du kich thich belief learning; drift qua lon co the lam target non-stationary.

### 5.6 Kien truc belief encoder

Architecture ablation:

- MO-HalfCheetah-2d: GRU tot nhat HV/UT.
- MO-Walker2d-3d: GRU tot nhat HV/UT.
- MO-Ant-4d: TCN tot nhat HV/UT, Transformer gan sat nhung khong dung dau.

Dien giai: GRU la default hop ly cho locomotion 2d/3d, nhung TCN co loi tren Ant-4d. Transformer khong vuot troi, co the do du lieu moi run chua du hoac history window ngan.

## 6. Diem manh cua thuat toan de xuat

1. Chat luong feasible front cao: main results cho thay HV/UT tot nhat tren da so dataset, dac biet khi objective dimension tang.
2. Kha nang xu ly constraint ro rang: Hopper cho thay bo feasibility giup tranh feasible collapse; COLA latest bang 0 HV trong khi LCMORL van cao.
3. Co co che cho preference drift: history feature, belief encoder, story evaluation va adaptive mix deu huong vao bai toan online.
4. Thiet ke module ro rang: code tach thanh data/replay, model heads, trainer loss, metric evaluation. De ablate va mo rong.
5. Co kha nang scale architecture: GRU/MLP/TCN/Transformer cung interface, cho phep chon backbone theo task.

## 7. Diem yeu va rui ro

1. Mot so thanh phan khong on dinh theo environment. `observed_only` hoac `no_history_belief` co the thang `belief_feasible`, cho thay belief fusion chua luon co ich.
2. Feasibility penalty co the qua bao thu hoac sai calibration. `no_feasibility` thang tren HalfCheetah-5d, nhung fail nang tren Hopper.
3. Front diversity chua luon tot. LCMORL co HV cao nhung front size thua baseline o mot so dataset; co nguy co tap trung vao vung reward cao thay vi phu deu Pareto front.
4. Hyperparameter sensitivity cao: history length, intent mix, drift deu co optimum khac nhau giua dataset.
5. Ket qua hien chu yeu la seed1. Chua co mean/std nhieu seed, nen chua ket luan duoc significance thong ke.
6. Bang tong hop chua dua `violation_rate` va story metrics, trong khi JSON co san. Dieu nay lam phan tich safety/adaptation chua day du.

## 8. Giai phap khac phuc

### 8.1 Calibrate lai feasibility module

Van de: cost penalty khong dong nhat giua task; `no_feasibility` tot hon tren mot so task nhung that bai tren Hopper.

Huong sua:

- Them option `--actor-constraint-risk {mean,cvar,mix}`.
- Neu chon `cvar`, actor penalty dung `predicted_actor_costs_cvar` thay vi `predicted_actor_costs` o `LCMORL/trainer.py:1419-1422`.
- Anneal `constraint_coef` va `cvar_alpha` theo training step thay vi co dinh.
- Log them calibration error cua cost head: `abs(predicted_cost - batch.constraints)` va violation false positive/negative.

### 8.2 Lam adaptive mix hoc duoc thay vi heuristic co dinh

Van de: `intent_mix` qua nhay; `intent_mix=1.0` co the lam HalfCheetah-5d HV bang 0.

Huong sua:

- Thay `mix * exp(-uncertainty)` bang mot gating head nho nhan `belief_mean`, `belief_std`, observed preference va budget.
- Them regularizer de gate khong bo preference quan sat qua som: `gate <= gate_max`, vi du 0.7 trong 30% step dau.
- Anneal `intent_mix` tu 0 len gia tri muc tieu.
- Neu fused preference lam utility giam lien tuc, fallback ve observed preference trong mot so update.

Code lien quan: `_intent_context` tai `LCMORL/trainer.py:618-707`, belief uncertainty tai `LCMORL/models.py:261-317`.

### 8.3 Cai thien front coverage

Van de: HV cao nhung front size khong luon cao; Q-Pensieve/COLA co the cho front day hon o mot so dataset.

Huong sua:

- Mo rong `PreferenceCoverageBuffer` de uu tien cell co feasible utility thap, khong chi utility trung binh.
- Cap nhat coverage bang feasible return/cost thay vi scalarized return don thuan.
- Them diversity regularizer tren preference-conditioned actions hoac returns gan Pareto archive.
- Luu archive feasible front online de sample preference vao vung front sparse.

Code lien quan: `LCMORL/curriculum.py:11-92`, `_sample_preference` tai `LCMORL/trainer.py:528-537`, update coverage tai `LCMORL/trainer.py:1264-1267`.

### 8.4 Chon belief encoder theo moi truong

Van de: GRU tot tren HalfCheetah-2d/Walker2d-3d, TCN tot tren Ant-4d.

Huong sua:

- Dat default theo family: GRU cho HalfCheetah/Walker, TCN cho Ant-4d+.
- Them script auto-select: train nhanh 100k step cho 4 encoder, chon encoder co feasible UT/HV cao nhat de train full.
- Neu dung Transformer, can tang data/regularization hoac giam so layer de tranh overfit.

Code lien quan: CLI `--belief-encoder` tai `LCMORL/main.py:63-68`, backbone trong `LCMORL/models.py:198-242`.

### 8.5 Bo sung evaluation va bao cao thong ke

Van de: ket qua hien la seed1 va bang chua co violation rate.

Huong sua:

- Chay `SEEDS=1 2 3 4 5` cho main va ablation.
- Tao bang mean +/- std cho HV/UT/ED/cost/front/violation_rate.
- Dua `violation_rate` vao `result_experiments.md`.
- Tach story metrics thanh bang rieng: `story_history_gain`, `post_change_pref_error`, `fused_budget_mae`. Cac metric nay da duoc tinh trong `evaluate_story` tai `LCMORL/trainer.py:969-1034`.

## 9. De xuat sua code cu the

| Uu tien | Viec can lam | File/vi tri | Loi ich ky vong |
| ------- | ------------ | ----------- | --------------- |
| Cao | Them actor penalty dung CVaR tuy chon | `LCMORL/trainer.py:1419-1422`, `LCMORL/models.py:605-656` | Tang an toan va lam feasibility nhat quan voi cost distribution. |
| Cao | Log violation rate/cost calibration vao train summary | `LCMORL/trainer.py:1480-1514` | De biet cost head dang under/over-estimate. |
| Cao | Them learned gating cho `adaptive_mix` | `LCMORL/models.py:327-432`, `LCMORL/trainer.py:659-680` | Giam do nhay cua `intent_mix`, tranh belief lam lech preference. |
| Trung binh | Coverage curriculum dua tren feasible utility | `LCMORL/curriculum.py`, `LCMORL/trainer.py:1264-1267` | Tang front size va phu Pareto front deu hon. |
| Trung binh | Auto-select belief encoder theo env | `experiments/run_selected_arch_ablation.sh`, `LCMORL/main.py` | Tranh dung cung mot encoder cho moi task. |
| Trung binh | Multi-seed summary | `experiments/summarize_lcmorl_ablation.py` hoac script moi | Ket qua co do tin cay thong ke hon. |
| Thap | Them bang story/adaptation vao result report | script tong hop ket qua | Chung minh loi ich belief trong preference drift ro hon. |

## 10. Ket luan

LCMORL la mot de xuat manh cho constrained online MORL: no ket hop belief over latent intent, preference-budget fusion va feasibility-aware training. Ket qua main cho thay LCMORL vuot baseline ve Feasible HV/UT tren phan lon dataset, dac biet o bai toan nhieu muc tieu va co constraint.

Tuy nhien, ablation chi ra rang thanh phan belief va feasibility chua phai luc nao cung mang lai loi ich. Diem can cai thien tiep theo la calibration cua cost/CVaR, adaptive mixing hoc duoc thay vi heuristic, va coverage objective de tang front diversity. Neu bo sung multi-seed va violation/story metrics, lap luan ve dong gop cua LCMORL se thuyet phuc hon nhieu.
