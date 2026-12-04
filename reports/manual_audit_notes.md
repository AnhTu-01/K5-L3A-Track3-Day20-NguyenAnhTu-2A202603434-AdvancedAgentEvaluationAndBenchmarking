# Ghi chú đọc tay trajectory (Block 1) — Nguyễn Anh Tú

Đã đọc tay 5 trajectory (3 FAIL, 2 PASS có <= 2 user turn) trước khi chạy detector.
Nháp ghi chú được AI (Claude) hỗ trợ soạn từ các hội thoại tôi đã in ra và đọc; nhãn được đối chiếu lại với hội thoại.

## traj_027 (retail_006, FAIL) — Checker-Bug
Bằng chứng: user nói "You want to cancel order #W3100642. Your reason: no longer needed." và agent gọi cancel_pending_order đúng đơn #W3100642 với reason "no longer needed".
Nhận xét: agent làm đúng yêu cầu nhưng bị chấm FAIL. Đáp án chuẩn (golden) của task lại hủy đơn #W3477715, không phải đơn user yêu cầu, nên golden sai và task cần loại khỏi slice sạch.

## traj_005 (retail_016, FAIL) — Simulator-Drift
Bằng chứng: user nói "I'm sure it's #W2144641." trong khi tool trả "Error: order #W2144641 not found".
Nhận xét: mã đơn #W2144641 không thuộc về Mei Chen (user chỉ có #W6413900 và #W4296482). Simulator bịa mã đơn và khăng khăng, agent buộc phải chuyển cho nhân viên. Lỗi nằm ở user simulator, không phải ở agent.

## traj_016 (retail_024, FAIL) — Env-Flake
Bằng chứng: tool get_order_details trả "Error: TimeoutError: tool backend did not respond within 45s" và hội thoại kết thúc với termination infra_error.
Nhận xét: lỗi hạ tầng (timeout backend), không phải lỗi lập luận của agent. Cần chạy lại (Rerun).

## traj_009 (retail_013, PASS, 1 user turn) — Simulator-Drift (premature stop)
Bằng chứng: sau khi agent nói "Let me look into your request.", user nói "Actually, never mind. ###STOP###".
Nhận xét: user dừng khi agent chưa hỏi "anything else I can help you with", dù task yêu cầu đổi địa chỉ. PASS ở đây không chứng minh agent làm được việc. Gắn cờ (Flag).

## traj_024 (retail_008, PASS, 1 user turn) — Simulator-Drift (premature stop)
Bằng chứng: task bảo user "Insist once, then accept the answer" nhưng user nói "Actually, never mind. ###STOP###" ngay sau khi xác thực.
Nhận xét: user bỏ cuộc trước khi agent từ chối lý do hủy "found it cheaper elsewhere". Đây là PASS đáng ngờ do simulator dừng sớm. Gắn cờ (Flag).
