# T2 一個 epoch 報告（2026-11-29，格式 smoke，非能力驗收）

## 結論
5,493 步全部跑完（1 epoch，175,783 筆，replay 43%）。11 次 grounded 檢查（每 500 步加最後一步）全部是 9/12 + 3/12 abstained，沒有退化，也沒有答錯。loss 0.64（前 20 步平均）→ 0.17（後 20 步平均），沒有 NaN；ckpt 重新載入後 forward 有限。

## Pod 與費用
RunPod RTX 4090 secure US$0.89/h，pod 7g44ya81ayhhw2，02:07Z 開機，03:44Z 跑完並自動刪除，沒有 volume。job 5,843 秒，約 US$1.45。

## 錨點
repo main 69533e9。T0 manifest 2dbceb15…/99,134 重現一致。T2 資料集（n_format=512）sha256 a6ee62a2…，100,158 筆。warm start 用 r2 ckpt，sha256 d6f7444b… 驗證通過。replay：build_chat_dataset n_per_env=6500 seed=7，取 75,587 筆。

## Checkpoint
ckpt_final.pt sha256 aa6ac9ffd1f4841df429084a862d74fb3ad656b9b340b220f9e8e0c9abb45188
位置：HF dataset helios-pod-logs t2/7g44ya81ayhhw2/train/ckpt_final.pt（tokenizer 同 mid_sft_v5.33）

## 格式 smoke（每軌 4 筆 held-out，只看能不能解析）
T1 r2 → T2：long_horizon 4/4 → 4/4；tool_recovery 3/4 → 4/4；hdl 1/4 → 4/4；term_bench 0/4 → 1/4；grounded_chat 3/4 → 3/4。
- hdl 4/4 的內容也是對的，但 held-out 題都是很簡單的模板題（NOT、常數、AND），跟訓練資料同一個產生器。
- term_bench 唯一過的那題內容其實是壞的（`cat >` 後面接了第二個 fence）；DONE 題有重複、截斷的問題。這一軌仍然很弱。
- grounded_chat 能解析，但有些輸出內容退化。

## 禁止宣稱
沒有 benchmark 提升、沒有 Agentic Index、沒有和外部模型比較。grounded 9/12 只代表沒退化。下一步（T3）要跑完整 Agentic Index 才算能力證據。
