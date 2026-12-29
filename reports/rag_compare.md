# So sánh truy xuất RAG: Naive vs Hybrid vs Rerank (GĐ4)

_Sinh tự động lúc 2026-12-26 08:49 UTC bằng `tripbot rag compare` (k=5, generate=True)._

> Lưu ý: điểm số **không** cùng thang giữa 3 chế độ (naive = cosine, hybrid = RRF rank score, rerank = logit cross-encoder). Chỉ so sánh **thứ hạng** và chất lượng kết quả.

## 1. [ten_rieng] Kokoro Café ở đâu, giá bao nhiêu?

### Mode `naive` (embed=16086.0ms, search=5083.5ms)

1. `(0.6950)` **Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt** > Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt > **5-Gía vé Kokoro Coffee** _(dalat_travel)_
2. `(0.6801)` **Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt** > Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt > \*Thông tin chi tiết kokoro cafe Nhật Bản Đà Lạt _(dalat_travel)_
3. `(0.6715)` **Top 50+ Địa Điểm Du Lịch Đà Lạt Đẹp và Đang HOT** > **Những quán cà phê view đẹp ở Đà Lạt** > **Kokoro Café**: _(vietnambooking)_
4. `(0.6340)` **Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt** > Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt _(dalat_travel)_
5. `(0.6319)` **Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt** > Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt > **2-Không gian kiến trúc của Kokoro Café – Nhật Bản – Đà Lạt** > \*Khu nhà nghỉ homestay Kokoro _(dalat_travel)_

### Mode `hybrid` (embed=23.2ms, search=96.8ms)

1. `(0.7000)` **Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt** > Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt _(dalat_travel)_
2. `(0.5909)` **Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt** > Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt > **5-Gía vé Kokoro Coffee** _(dalat_travel)_
3. `(0.4444)` **Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt** > Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt > \*Thông tin chi tiết kokoro cafe Nhật Bản Đà Lạt _(dalat_travel)_
4. `(0.4444)` **Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt** > Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt > **2-Không gian kiến trúc của Kokoro Café – Nhật Bản – Đà Lạt** > \*Không gian quán cà phê Kokoro _(dalat_travel)_
5. `(0.3929)` **Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt** > Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt > **1-Đường đi nước bước đến với Kokoro Café Nhật Bản – Đà Lạt** _(dalat_travel)_

### Mode `rerank` (embed=16.6ms, search=91.3ms, rerank=7925.9ms)

1. `(0.9650)` **Top 50+ Địa Điểm Du Lịch Đà Lạt Đẹp và Đang HOT** > **Những quán cà phê view đẹp ở Đà Lạt** > **Kokoro Café**: _(vietnambooking)_
2. `(0.9583)` **Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt** > Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt > **5-Gía vé Kokoro Coffee** _(dalat_travel)_
3. `(0.9528)` **Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt** > Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt > \*Thông tin chi tiết kokoro cafe Nhật Bản Đà Lạt _(dalat_travel)_
4. `(0.9053)` **Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt** > Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt > **2-Không gian kiến trúc của Kokoro Café – Nhật Bản – Đà Lạt** > \*Khu nhà nghỉ homestay Kokoro _(dalat_travel)_
5. `(0.7630)` **Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt** > Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt _(dalat_travel)_

### Trả lời Gemini (`gemini-3.1-flash-lite`, 1560ms)

Kokoro Café có thông tin như sau:

*   **Địa chỉ:** Khu du lịch Lá Phong, 45 Đặng Thái Thân, Phường 3, TP. Đà Lạt [1], [3].
*   **Giá vé tham quan:** 40.000 VNĐ/người [1], [2], [3].

*Lưu ý: Thông tin về giá vé và địa chỉ có thể đã thay đổi theo thời gian.*

_Nguồn dùng: [1] Top 50+ Địa Điểm Du Lịch Đà Lạt Đẹp và Đang HOT | [3] Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt | [2] Kokoro Café – Có một Nhật Bản thu nhỏ giữa lòng Đà Lạt_

## 2. [ngu_nghia] quán cà phê view rừng thông yên tĩnh

### Mode `naive` (embed=16.7ms, search=46.1ms)

1. `(0.6334)` **Top 7 Điểm Săn Mây Đà Lạt Đẹp Mê Mẫn - Có Thể Bạn Chưa Biết** > **LƯU NGAY NHỮNG ĐIỂM ĐẾN TUYỆT VỜI ĐỂ SĂN MÂY ĐÀ LẠT** > **Sleep Box Horizone Coffee – Đồi thông lãng đãng trong sương sớm** _(vietnambooking)_
2. `(0.6231)` **Những quán cafe đẹp và độc tại Đà Lạt** > Những quán cafe đẹp và độc tại Đà Lạt > Những quán cafe đẹp và độc tại Đà Lạt > Cho quán hẳn _(dalat_travel)_
3. `(0.6189)` **Quán cà phê siêu HOT Mountain View Đà Lạt cực chất 2023** > **Mountain View Đà Lạt có gì mà hấp dẫn đến vậy?** > **1. Thiết kế bắt mắt** _(vietnambooking)_
4. `(0.6109)` **Tọa độ “sống ảo” Ixora Đà Lạt có gì đặc sắc và thú vị?** > **Ixora Đà Lạt có gì hấp dẫn?** > **1. Khung cảnh thơ mộng** _(vietnambooking)_
5. `(0.6052)` **Những quán cafe đẹp và độc tại Đà Lạt** > Những quán cafe đẹp và độc tại Đà Lạt > Những quán cafe đẹp và độc tại Đà Lạt > View chụp ảnh đẹp _(dalat_travel)_

### Mode `hybrid` (embed=17.2ms, search=84.2ms)

1. `(0.5588)` **Kombi Land Đà Lạt - Ốc đảo xương rồng “triệu view”** > **Chơi gì ở Kombi Land Đà Lạt?** > **Thưởng thức cà phê Kombi Land Đà Lạt** _(vietnambooking)_
2. `(0.5000)` **Top 7 Điểm Săn Mây Đà Lạt Đẹp Mê Mẫn - Có Thể Bạn Chưa Biết** > **LƯU NGAY NHỮNG ĐIỂM ĐẾN TUYỆT VỜI ĐỂ SĂN MÂY ĐÀ LẠT** > **Sleep Box Horizone Coffee – Đồi thông lãng đãng trong sương sớm** _(vietnambooking)_
3. `(0.3333)` **Những quán cafe đẹp và độc tại Đà Lạt** > Những quán cafe đẹp và độc tại Đà Lạt > Những quán cafe đẹp và độc tại Đà Lạt > Cho quán hẳn _(dalat_travel)_
4. `(0.3333)` **Phố núi Đà Lạt – bản flow ngọt lành mang lại sự yên tĩnh cho tâm hồn** > Phố núi Đà Lạt – bản flow ngọt lành mang lại sự yên tĩnh cho tâm hồn > Chậm nhưng không trễ nải, đó là cái riêng của người Đà Lạt _(dalattrip)_
5. `(0.2667)` **Bí kíp du lịch Đà Lạt tháng 5 VietnamBooking.com** > **Đà Lạt tháng 5 có gì đặc biệt?** > **Ngắm thành phố bình yên từ những quán cà phê** _(vietnambooking)_

### Mode `rerank` (embed=16.8ms, search=88.1ms, rerank=809.1ms)

1. `(0.9773)` **Vé máy bay Vietjet đi Đà Lạt: Lựa chọn tối ưu cho kỳ nghỉ dưỡng** > **Danh sách các quán cà phê "view triệu đô" không thể bỏ lỡ mùa này** _(vietnambooking)_
2. `(0.9596)` **Kinh nghiệm săn mây Đà Lạt bao chuẩn dành cho tín đồ mê thiên nhiên** > **2. Top các địa điểm săn mây view cực chill tại Đà Lạt** > **2.7. Săn mây tại các quán coffee ở Đà Lạt** > **2.7.3. Horizon Coffee Đà Lạt** _(pystravel)_
3. `(0.8884)` **khách sạn đà lạt giá rẻ view đẹp / Đặt phòng ngay** > **TOP 15+ KHÁCH SẠN ĐÀ LẠT VIEW ĐẸP NGẤT NGÂY** > **Đợi Một Người Homestay** _(vietnambooking)_
4. `(0.8828)` **Tọa độ “sống ảo” Ixora Đà Lạt có gì đặc sắc và thú vị?** > **Ixora Đà Lạt có gì hấp dẫn?** > **1. Khung cảnh thơ mộng** _(vietnambooking)_
5. `(0.8010)` **Tulutula Đà Lạt - Quán cà phê với không gian xanh mướt** > **Tulutula Đà Lạt có gì đặc sắc?** > **1. Quán cà phê với không gian xanh** _(vietnambooking)_

### Trả lời Gemini (`gemini-3.1-flash-lite`, 1448ms)

Dưới đây là một số quán cà phê tại Đà Lạt có view rừng thông và không gian yên tĩnh/gần gũi thiên nhiên:

*   **Horizon Coffee:** Được ví như "khu vườn trên mây", quán có view 360 độ nhìn thẳng ra rừng thông bạt ngàn của thung lũng phía dưới [1], [2]. Đây là địa điểm lý tưởng để cảm nhận không khí trong lành và yên bình [2].
*   **Ixora Đà Lạt:** Nằm giữa rừng thông với không gian mở xanh mát, quán tọa lạc bên sườn đồi, cho phép ngắm nhìn khung cảnh thiên nhiên hùng vĩ của thung lũng [4].
*   **Tulutula Đà Lạt:** Tọa lạc trên đỉnh đồi, quán mang đến tầm nhìn ra rừng thông và rừng cà phê xanh mướt, giúp du khách tận hưởng không khí núi rừng [5].
*   **Đợi Một Người Homestay:** Có quán cà phê hoặc căn nhà kính nằm bên mặt hồ, đón trọn view thung lũng và rừng thông bạt ngàn [3].

*Lưu ý: Thông tin về giá vé, giờ mở cửa hoặc tình trạng hoạt động của các địa điểm có thể đã thay đổi theo thời gian.*

_Nguồn dùng: [1] Vé máy bay Vietjet đi Đà Lạt: Lựa chọn tối ưu cho kỳ nghỉ dưỡng | [2] Kinh nghiệm săn mây Đà Lạt bao chuẩn dành cho tín đồ mê thiên nhiên | [4] Tọa độ “sống ảo” Ixora Đà Lạt có gì đặc sắc và thú vị? | [5] Tulutula Đà Lạt - Quán cà phê với không gian xanh mướt | [3] khách sạn đà lạt giá rẻ view đẹp | Đặt phòng ngay_

## 3. [tieng_anh] best waterfall with alpine coaster in Dalat

### Mode `naive` (embed=16.9ms, search=46.3ms)

1. `(0.6853)` **DALAT TOURIST ATTRACTIONS – FULL LIST** > DALAT TOURIST ATTRACTIONS – FULL LIST > **WATERFALLS IN DALAT** _(dalattrip)_
2. `(0.6821)` **DALAT TOURIST ATTRACTIONS – FULL LIST** > DALAT TOURIST ATTRACTIONS – FULL LIST > **WATERFALLS IN DALAT** _(dalattrip)_
3. `(0.6768)` **Dalat travel guide: full experiences with useful travel tips** > Dalat travel guide: full experiences with useful travel tips > **Famous tourist spots in Dalat** _(dalattrip)_
4. `(0.6671)` **Top 10 things to do in Dalat city – personal opinion** > Top 10 things to do in Dalat city – personal opinion > 2. Take Alpine coasters _(dalattrip)_
5. `(0.6646)` **Travel Guide to Datanla Falls: Highlights & What to See** > **II. Highlights of Datanla Falls** _(vietnamdiscovery)_

### Mode `hybrid` (embed=16.7ms, search=83.2ms)

1. `(0.5000)` **DALAT TOURIST ATTRACTIONS – FULL LIST** > DALAT TOURIST ATTRACTIONS – FULL LIST > **WATERFALLS IN DALAT** _(dalattrip)_
2. `(0.5000)` **Travel Guide to Datanla Falls: Highlights & What to See** > **II. Highlights of Datanla Falls** _(vietnamdiscovery)_
3. `(0.5000)` **DALAT TOUR PACKAGE** > DALAT TOUR PACKAGE > **ITINERARY OF DALAT TOUR PACKAGE IN 3DAYS 2 NIGHTS** > **DAY 1: THE FIRST SWEET TASTE OF DALAT** _(dalattrip)_
4. `(0.4048)` **DALAT TOURIST ATTRACTIONS – FULL LIST** > DALAT TOURIST ATTRACTIONS – FULL LIST > **WATERFALLS IN DALAT** _(dalattrip)_
5. `(0.3167)` **Dalat travel guide: full experiences with useful travel tips** > Dalat travel guide: full experiences with useful travel tips > **Famous tourist spots in Dalat** _(dalattrip)_

### Mode `rerank` (embed=16.9ms, search=85.1ms, rerank=818.5ms)

1. `(0.9803)` **Top 10 things to do in Dalat city – personal opinion** > Top 10 things to do in Dalat city – personal opinion > 2. Take Alpine coasters _(dalattrip)_
2. `(0.9785)` **DALAT TOUR PACKAGE** > DALAT TOUR PACKAGE > **ITINERARY OF DALAT TOUR PACKAGE IN 3DAYS 2 NIGHTS** > **DAY 1: THE FIRST SWEET TASTE OF DALAT** _(dalattrip)_
3. `(0.9765)` **Travel Guide to Datanla Falls: Highlights & What to See** > **II. Highlights of Datanla Falls** _(vietnamdiscovery)_
4. `(0.9754)` **DISCOVER DA LAT WATERFALL TOUR** > DISCOVER DA LAT WATERFALL TOUR > Known as the tour of waterfalls in Dalat _(dalattrip)_
5. `(0.9527)` **DALAT TOURIST ATTRACTIONS – FULL LIST** > DALAT TOURIST ATTRACTIONS – FULL LIST > **WATERFALLS IN DALAT** _(dalattrip)_

### Trả lời Gemini (`gemini-3.1-flash-lite`, 1485ms)

Thác nước tốt nhất có hệ thống máng trượt (alpine coaster) tại Đà Lạt là thác Datanla [3], [5].

Dưới đây là một số thông tin về hệ thống này:
* **Đặc điểm:** Đây là hệ thống máng trượt dài nhất tại Việt Nam và Đông Nam Á với tổng chiều dài 2.400 mét [3].
* **Trải nghiệm:** Máng trượt đưa du khách xuyên qua rừng thông để ngắm nhìn vẻ đẹp của thác từ trên cao [3]. Xe trượt dành cho 2 người, có hệ thống phanh tay để điều chỉnh tốc độ (tốc độ trung bình 10-20 km/h, tối đa 40 km/h) và cảm biến tự động để giữ khoảng cách an toàn [1].
* **Hoạt động khác:** Ngoài máng trượt, khu du lịch thác Datanla còn cung cấp nhiều hoạt động mạo hiểm khác như đu dây vượt thác (canyoning) và các trò chơi trên cao (high rope course) [3], [5].

*Lưu ý: Thông tin về giá vé và các chi tiết vận hành có thể đã thay đổi theo thời gian.*

_Nguồn dùng: [3] Travel Guide to Datanla Falls: Highlights & What to See | [5] DALAT TOURIST ATTRACTIONS – FULL LIST | [1] Top 10 things to do in Dalat city – personal opinion_

## 4. [san_may] săn mây Đà Lạt ở đâu đẹp, mấy giờ đi?

### Mode `naive` (embed=17.1ms, search=45.8ms)

1. `(0.7947)` **[Hot] Địa điểm săn mây Đà Lạt hấp dẫn mới nhất** > **Thời gian săn mây Đà Lạt lý tưởng nhất** > **2. Thời gian di chuyển** _(vietnambooking)_
2. `(0.7768)` **Kinh nghiệm săn mây Đà Lạt bao chuẩn dành cho tín đồ mê thiên nhiên** > **1. Thời điểm lý tưởng để săn mây ở Đà Lạt** > **1.2. Thời gian săn mây trong ngày** _(pystravel)_
3. `(0.7743)` **[Hot] Địa điểm săn mây Đà Lạt hấp dẫn mới nhất** > **Săn mây Đà Lạt ở đâu đẹp nhất?** > **1. Đồi Đa Phú** _(vietnambooking)_
4. `(0.7678)` **Các địa điểm săn mây ở Đà Lạt hot nhất khiến bạn u mê quên lối về** > **II. Các địa điểm săn mây đẹp nhất ở Đà Lạt** > **10. Đỉnh Langbiang - Điểm săn mây nóc nhà Đà Lạt** _(pystravel)_
5. `(0.7664)` **Các địa điểm săn mây ở Đà Lạt hot nhất khiến bạn u mê quên lối về** > **II. Các địa điểm săn mây đẹp nhất ở Đà Lạt** > **5. Đồi Trại Mát Đà Lạt - Điểm săn mây lý tưởng** _(pystravel)_

### Mode `hybrid` (embed=16.5ms, search=88.7ms)

1. `(0.5000)` **[Hot] Địa điểm săn mây Đà Lạt hấp dẫn mới nhất** > **Thời gian săn mây Đà Lạt lý tưởng nhất** > **2. Thời gian di chuyển** _(vietnambooking)_
2. `(0.5000)` **Săn mây Đà Lạt tháng mấy để có trải nghiệm hoàn hảo** > **2. Săn mây Đà lạt vào tháng mấy?** > **2.2. Săn mây Đà Lạt vào mấy giờ?** _(pystravel)_
3. `(0.3333)` **Kinh nghiệm săn mây Đà Lạt bao chuẩn dành cho tín đồ mê thiên nhiên** > **1. Thời điểm lý tưởng để săn mây ở Đà Lạt** > **1.2. Thời gian săn mây trong ngày** _(pystravel)_
4. `(0.3333)` **Săn mây Đà Lạt tháng mấy để có trải nghiệm hoàn hảo** > **1. Du lịch Đà Lạt - trải nghiệm săn mây yên bình, thơ mộng** _(pystravel)_
5. `(0.2500)` **[Hot] Địa điểm săn mây Đà Lạt hấp dẫn mới nhất** > **Săn mây Đà Lạt ở đâu đẹp nhất?** > **1. Đồi Đa Phú** _(vietnambooking)_

### Mode `rerank` (embed=16.9ms, search=92.2ms, rerank=787.1ms)

1. `(0.9972)` **Các địa điểm săn mây ở Đà Lạt hot nhất khiến bạn u mê quên lối về** > **III. Bỏ túi những bí kíp săn mây ở Đà Lạt** > **1. Thời gian lý tưởng để săn mây** _(pystravel)_
2. `(0.9972)` **Kinh nghiệm săn mây Đà Lạt bao chuẩn dành cho tín đồ mê thiên nhiên** > **1. Thời điểm lý tưởng để săn mây ở Đà Lạt** > **1.2. Thời gian săn mây trong ngày** _(pystravel)_
3. `(0.9969)` **Các địa điểm săn mây ở Đà Lạt hot nhất khiến bạn u mê quên lối về** > **II. Các địa điểm săn mây đẹp nhất ở Đà Lạt** > **10. Đỉnh Langbiang - Điểm săn mây nóc nhà Đà Lạt** _(pystravel)_
4. `(0.9961)` **Du lịch Đà Lạt tháng 6 – Bí kíp săn mây giữa lòng thành phố ngàn hoa** > **Đà Lạt tháng 6, đi đâu săn mây?** > **Đồi chè Cầu Đất** _(vietnambooking)_
5. `(0.9955)` **[Hot] Địa điểm săn mây Đà Lạt hấp dẫn mới nhất** > **Săn mây Đà Lạt ở đâu đẹp nhất?** > **8. Linh Quy Pháp Ẩn - Bảo Lộc** _(vietnambooking)_

### Trả lời Gemini (`gemini-3.1-flash-lite`, 1588ms)

Chào bạn, dưới đây là thông tin về việc săn mây tại Đà Lạt dựa trên tài liệu cung cấp:

**Các địa điểm săn mây đẹp:**
*   **Đồi chè Cầu Đất:** Được xem là địa điểm lý tưởng nhất, đặc biệt là khu vực cầu gỗ [4].
*   **Đỉnh Langbiang:** Được ví như "nóc nhà Đà Lạt", nơi bạn có thể ngắm nhìn biển mây phủ kín thành phố [3].
*   **Chùa Linh Quy Pháp Ẩn (Bảo Lộc):** Nổi tiếng với khung cảnh "cổng trời" và những tầng mây lướt qua đồi núi [5].

**Thời gian lý tưởng để săn mây:**
*   **Mùa:** Thời điểm lý tưởng nhất là vào mùa đông hoặc đầu xuân [1].
*   **Giờ trong ngày:** 
    *   Các nguồn tài liệu gợi ý khung giờ săn mây đẹp nhất là từ 5h00 đến 7h00 sáng [1], [2].
    *   Để kịp đón khoảnh khắc đẹp nhất, nếu lưu trú tại trung tâm thành phố, bạn nên xuất phát từ khoảng 4h00 đến 5h00 sáng tùy vào khoảng cách di chuyển [1], [2].
    *   Riêng tại đồi chè Cầu Đất, buổi sáng sớm là thời điểm mây dày và đẹp nhất [4]. Tại chùa Linh Quy Pháp Ẩn, bình minh và hoàng hôn là hai khoảnh khắc đẹp nhất [5].

*Lưu ý: Thông tin về giờ mở cửa, giá vé và các chi tiết khác có thể đã thay đổi theo thời gian.*

_Nguồn dùng: [4] Du lịch Đà Lạt tháng 6 – Bí kíp săn mây giữa lòng thành phố ngàn hoa | [3] Các địa điểm săn mây ở Đà Lạt hot nhất khiến bạn u mê quên lối về | [5] [Hot] Địa điểm săn mây Đà Lạt hấp dẫn mới nhất | [1] Các địa điểm săn mây ở Đà Lạt hot nhất khiến bạn u mê quên lối về | [2] Kinh nghiệm săn mây Đà Lạt bao chuẩn dành cho tín đồ mê thiên nhiên_

## 5. [gia_gio] giá vé thác Datanla

### Mode `naive` (embed=17.5ms, search=46.2ms)

1. `(0.7526)` **Thông tin chi tiết nhất về thác Datanla Đà Lạt năm 2024** > **Giá vé tham quan thác Datanla** _(vietnambooking)_
2. `(0.6960)` **Danh sách khách sạn Đà Lạt và kinh nghiệm đặt phòng chi tiết** > **Gợi ý thêm địa điểm tham quan ở ngoại ô Đà Lạt** > **Thác Datanla** _(vietnambooking)_
3. `(0.6777)` **Trải nghiệm đi du lịch Đà Lạt 1 ngày, rong chơi quên lối về** > **Lịch trình đi tour du lịch Đà Lạt trong ngày** > **Chiều: Quảng trường Lâm Viên - Thác Datanla - Ga Đà Lạt** _(vietnambooking)_
4. `(0.6758)` **Update bảng giá các điểm tham quan Đà Lạt năm 2016** > Update bảng giá các điểm tham quan Đà Lạt năm 2016 _(pystravel)_
5. `(0.6652)` **Trò chơi mạo hiểm nhất định phải thử khi ghé thăm Đà Lạt** > Trò chơi mạo hiểm nhất định phải thử khi ghé thăm Đà Lạt _(pystravel)_

### Mode `hybrid` (embed=16.5ms, search=77.7ms)

1. `(0.7500)` **Trải nghiệm đi du lịch Đà Lạt 1 ngày, rong chơi quên lối về** > **Lịch trình đi tour du lịch Đà Lạt trong ngày** > **Chiều: Quảng trường Lâm Viên - Thác Datanla - Ga Đà Lạt** _(vietnambooking)_
2. `(0.6667)` **Thông tin chi tiết nhất về thác Datanla Đà Lạt năm 2024** > **Giá vé tham quan thác Datanla** _(vietnambooking)_
3. `(0.5333)` **Danh sách khách sạn Đà Lạt và kinh nghiệm đặt phòng chi tiết** > **Gợi ý thêm địa điểm tham quan ở ngoại ô Đà Lạt** > **Thác Datanla** _(vietnambooking)_
4. `(0.4762)` **Thông tin chi tiết nhất về thác Datanla Đà Lạt năm 2024** > **Thác Datanla có gì chơi?** _(vietnambooking)_
5. `(0.3611)` **Thông tin chi tiết nhất về thác Datanla Đà Lạt năm 2024** > **Giá vé tham quan thác Datanla** _(vietnambooking)_

### Mode `rerank` (embed=16.6ms, search=80.2ms, rerank=716.0ms)

1. `(0.9992)` **Thông tin chi tiết nhất về thác Datanla Đà Lạt năm 2024** > **Giá vé tham quan thác Datanla** _(vietnambooking)_
2. `(0.9979)` **Danh sách khách sạn Đà Lạt và kinh nghiệm đặt phòng chi tiết** > **Gợi ý thêm địa điểm tham quan ở ngoại ô Đà Lạt** > **Thác Datanla** _(vietnambooking)_
3. `(0.9962)` **Kinh nghiệm đi du lịch Đà Lạt mới nhất Vietnam Booking** > **Những điểm du lịch hấp dẫn bậc nhất Đà Lạt** > **2. Thác Datanla** _(vietnambooking)_
4. `(0.9953)` **Trải nghiệm đi du lịch Đà Lạt 1 ngày, rong chơi quên lối về** > **Lịch trình đi tour du lịch Đà Lạt trong ngày** > **Chiều: Quảng trường Lâm Viên - Thác Datanla - Ga Đà Lạt** _(vietnambooking)_
5. `(0.9845)` **Update bảng giá các điểm tham quan Đà Lạt năm 2016** > Update bảng giá các điểm tham quan Đà Lạt năm 2016 _(pystravel)_

### Trả lời Gemini (`gemini-3.1-flash-lite`, 1538ms)

Chào bạn, tôi là TripBot. Dưới đây là thông tin về giá vé thác Datanla dựa trên các tài liệu được cung cấp (lưu ý: giá vé có thể đã thay đổi theo thời gian):

*   **Vé vào cổng:**
    *   Người lớn: 30.000 đồng [1], [2], [3] (một số nguồn cũ ghi 20.000 đồng [4], [5]).
    *   Trẻ em: 10.000 đồng [1], [3], [5].
*   **Vé xe trượt/máng trượt:**
    *   Một chiều (đã bao gồm phí tham quan): Người lớn 80.000 đồng, trẻ em 60.000 đồng [1].
    *   Khứ hồi (đã bao gồm phí tham quan): Người lớn 170.000 đồng, trẻ em 100.000 đồng [1].
    *   *Lưu ý:* Một số tài liệu cũ ghi giá vé máng trượt khứ hồi là 50.000 đồng [2], [4], [5].
*   **Các dịch vụ khác:**
    *   Đu dây băng rừng: Người lớn 350.000 đồng, trẻ em 200.000 đồng [1].
    *   Đu dây vượt thác: 1.650.000 đồng (áp dụng chung cho người lớn và trẻ em) [1].
    *   Cáp treo (từ thác 1 qua thác 2): 40.000 đồng/người [4].

_Nguồn dùng: [1] Thông tin chi tiết nhất về thác Datanla Đà Lạt năm 2024 | [2] Danh sách khách sạn Đà Lạt và kinh nghiệm đặt phòng chi tiết | [3] Kinh nghiệm đi du lịch Đà Lạt mới nhất Vietnam Booking | [4] Trải nghiệm đi du lịch Đà Lạt 1 ngày, rong chơi quên lối về | [5] Update bảng giá các điểm tham quan Đà Lạt năm 2016_

## 6. [gia_dinh] lịch trình 2 ngày Đà Lạt cho gia đình có trẻ nhỏ

### Mode `naive` (embed=22.2ms, search=51.2ms)

1. `(0.6561)` **Tour Đà Lạt 3 Ngày 2 Đêm - Du Lịch Đà Lạt Giá Rẻ - Tour Đà lạt** > Tour Đà Lạt 3 Ngày 2 Đêm – Du Lịch Đà Lạt Giá Rẻ > Mục lục3 mục _(dalat_travel)_
2. `(0.6542)` **Kinh nghiệm khi đi tour du lịch Đà Lạt cho gia đình 2024** > **Những thắng cảnh không thể bỏ qua khi đi tour du lịch Đà Lạt cho gia đình** > **1. Vườn thú phong cách Úc - Zoodoo** _(vietnambooking)_
3. `(0.6528)` **Tour Đà Lạt 3 Ngày 2 Đêm - Du Lịch Đà Lạt Giá Rẻ - Tour Đà lạt** > Tour Đà Lạt 3 Ngày 2 Đêm – Du Lịch Đà Lạt Giá Rẻ > Mục lục3 mục _(dalat_travel)_
4. `(0.6502)` **Tour du lịch Đà Lạt Lễ 2/9 mới nhất/ Vietnam Booking** > Tour du lịch Đà Lạt Lễ 2/9 mới nhất/ Vietnam Booking _(vietnambooking)_
5. `(0.6481)` **Tour Đà Lạt 2 Ngày 1 Đêm - Check in điểm hot Đà Lạt - Tour Đà lạt** > Tour Đà Lạt 2 Ngày 1 Đêm – Check in điểm hot Đà Lạt > Mục lục2 mục _(dalat_travel)_

### Mode `hybrid` (embed=16.6ms, search=93.6ms)

1. `(0.5000)` **Tour Đà Lạt 3 Ngày 2 Đêm - Du Lịch Đà Lạt Giá Rẻ - Tour Đà lạt** > Tour Đà Lạt 3 Ngày 2 Đêm – Du Lịch Đà Lạt Giá Rẻ > Mục lục3 mục _(dalat_travel)_
2. `(0.5000)` **Kinh nghiệm khi đi tour du lịch Đà Lạt cho gia đình 2024** > **Nên đi tour du lịch Đà Lạt cho gia đình vào thời điểm nào?** _(vietnambooking)_
3. `(0.4444)` **Kinh nghiệm khi đi tour du lịch Đà Lạt cho gia đình 2024** > **Những thắng cảnh không thể bỏ qua khi đi tour du lịch Đà Lạt cho gia đình** > **1. Vườn thú phong cách Úc - Zoodoo** _(vietnambooking)_
4. `(0.3333)` **Kinh nghiệm khi đi tour du lịch Đà Lạt cho gia đình 2024** > **Nên đi tour du lịch Đà Lạt cho gia đình bằng phương tiện gì?** > **Phương tiện di chuyển tại Đà Lạt** > **Taxi** _(vietnambooking)_
5. `(0.2500)` **Tour Đà Lạt 3 Ngày 2 Đêm - Du Lịch Đà Lạt Giá Rẻ - Tour Đà lạt** > Tour Đà Lạt 3 Ngày 2 Đêm – Du Lịch Đà Lạt Giá Rẻ > Mục lục3 mục _(dalat_travel)_

### Mode `rerank` (embed=16.2ms, search=98.1ms, rerank=925.9ms)

1. `(0.9786)` **Kinh nghiệm khi đi tour du lịch Đà Lạt cho gia đình 2024** > **Những thắng cảnh không thể bỏ qua khi đi tour du lịch Đà Lạt cho gia đình** > **5. Làng Cù Lần** _(vietnambooking)_
2. `(0.9380)` **Kinh nghiệm khi đi tour du lịch Đà Lạt cho gia đình 2024** > **Những thắng cảnh không thể bỏ qua khi đi tour du lịch Đà Lạt cho gia đình** > **1. Vườn thú phong cách Úc - Zoodoo** _(vietnambooking)_
3. `(0.8862)` **Tour Madagui - Đà Lạt Teambuilding 2 ngày 1 đêm từ TP.HCM** > Tour Madagui - Đà Lạt Teambuilding 2 ngày 1 đêm từ TP.HCM > Chính sách trẻ em _(pystravel)_
4. `(0.8659)` **Tour du lịch Đà Lạt 2 ngày 2 đêm trọn gói giá rẻ Vietnam Booking** > Tour du lịch Đà Lạt 2 ngày 2 đêm trọn gói giá rẻ Vietnam Booking _(vietnambooking)_
5. `(0.8565)` **Tour du lịch Đà Lạt 2 ngày 2 đêm trọn gói giá rẻ Vietnam Booking** > Tour du lịch Đà Lạt 2 ngày 2 đêm trọn gói giá rẻ Vietnam Booking _(vietnambooking)_

### Trả lời Gemini (`gemini-3.1-flash-lite`, 1861ms)

Chào bạn, với lịch trình 2 ngày tại Đà Lạt cho gia đình có trẻ nhỏ, bạn có thể tham khảo các điểm đến phù hợp sau đây (lưu ý thông tin về giá vé, giờ mở cửa có thể thay đổi theo thời gian):

*   **Vườn thú Zoodoo:** Cách trung tâm khoảng 40km, là điểm đến lý tưởng cho trẻ nhỏ để tham quan và tương tác với các loài động vật như kangaroo, lạc đà Alpaca, ngựa lùn [2].
    *   Giờ hoạt động: 9h00 - 16h00 hàng ngày [2].
    *   Giá vé: Khoảng 50.000 - 100.000 đồng/người [2].
    *   Lưu ý: Nên đăng ký trước để được ghép đoàn tham quan cùng hướng dẫn viên [2].
*   **Dalat Milk Farm:** Nơi các em nhỏ có thể nô đùa trên cỏ, cho bò ăn và tham quan nhà máy chế biến sữa [1].
    *   Đặc điểm: Có khung cảnh mộng mơ với những ngôi nhà gỗ châu Âu, đặc biệt có mùa hoa vàng vào tháng 11 và 12 [1].
*   **Các điểm tham quan khác:** Bạn có thể kết hợp tham quan các địa điểm như QUE Garden, Đồi chè Cầu Đất, đỉnh LangBiang (trải nghiệm xe jeep), Nhà thờ Domain De Marie, Nhà thờ Con Gà, Nhà thờ Cam Ly và trải nghiệm hái dâu tây tại vườn [5].

**Lưu ý về chính sách trẻ em (tùy theo tour):**
*   Từ 1 - 5 tuổi: Thường miễn phí (ăn, ngủ ghép cùng gia đình) [3].
*   Từ 6 - 10 tuổi: Thường tính 75% giá vé (ngủ ghép cùng gia đình) [3].
*   Từ 11 tuổi trở lên: Thường tính như người lớn [3].

*Lưu ý: Thông tin về giá vé, giờ mở cửa và chính sách có thể đã thay đổi theo thời gian.*

_Nguồn dùng: [2] Kinh nghiệm khi đi tour du lịch Đà Lạt cho gia đình 2024 | [1] Kinh nghiệm khi đi tour du lịch Đà Lạt cho gia đình 2024 | [5] Tour du lịch Đà Lạt 2 ngày 2 đêm trọn gói giá rẻ Vietnam Booking | [3] Tour Madagui - Đà Lạt Teambuilding 2 ngày 1 đêm từ TP.HCM_

## 7. [am_thuc] đặc sản Đà Lạt nên ăn gì buổi tối

### Mode `naive` (embed=16.4ms, search=46.3ms)

1. `(0.6869)` **Chợ Đà Lạt - Địa điểm check in không thể bỏ qua khi đến Đà Lạt** > **Ăn gì? Chơi gì ở Chợ Đà Lạt** > **7 Món ăn được yêu thích nhất chợ đêm** _(vietnambooking)_
2. `(0.6798)` **Đà Lạt buổi tối đi đâu vừa đẹp vừa vui?** > **Chợ đêm Đà Lạt** _(vietnambooking)_
3. `(0.6760)` **Du lịch Đà Lạt tháng 8 để tận hưởng nhịp sống chậm giữa mùa sương mờ** > **6. Thiên đường ẩm thực ngày mưa: Ăn gì để sưởi ấm chiếc bụng đói?** _(pystravel)_
4. `(0.6670)` **Điểm danh 10 đặc sản Đà Lạt mùa thu tuyệt đối không thể bỏ qua** > Lẩu gà lá é _(pystravel)_
5. `(0.6670)` **Ăn sáng, trưa, chiều, tối trong 3 ngày ở Đà Lạt** > Ăn sáng, trưa, chiều, tối trong 3 ngày ở Đà Lạt > Bữa tối ở Đà Lạt chắc chắn là nhiều món > 2. Nướng ngói Cu Đức _(dalattrip)_

### Mode `hybrid` (embed=16.0ms, search=90.6ms)

1. `(0.5000)` **Chợ Đà Lạt - Địa điểm check in không thể bỏ qua khi đến Đà Lạt** > **Ăn gì? Chơi gì ở Chợ Đà Lạt** > **7 Món ăn được yêu thích nhất chợ đêm** _(vietnambooking)_
2. `(0.5000)` **Thời tiết Đà Lạt tháng 8 cùng những trải nghiệm đáng nhớ** > **THỜI TIẾT ĐÀ LẠT THÁNG 8 CÓ GÌ ĐẶC BIỆT** _(vietnambooking)_
3. `(0.3333)` **Đà Lạt buổi tối đi đâu vừa đẹp vừa vui?** > **Chợ đêm Đà Lạt** _(vietnambooking)_
4. `(0.3333)` **Ăn sáng, trưa, chiều, tối trong 3 ngày ở Đà Lạt** > Ăn sáng, trưa, chiều, tối trong 3 ngày ở Đà Lạt > Đà Lạt ăn gì vào buổi sáng? _(dalattrip)_
5. `(0.2500)` **Du lịch Đà Lạt tháng 8 để tận hưởng nhịp sống chậm giữa mùa sương mờ** > **6. Thiên đường ẩm thực ngày mưa: Ăn gì để sưởi ấm chiếc bụng đói?** _(pystravel)_

### Mode `rerank` (embed=16.5ms, search=92.9ms, rerank=764.6ms)

1. `(0.9965)` **Điểm danh 10 đặc sản Đà Lạt mùa thu tuyệt đối không thể bỏ qua** > Bánh tráng nướng _(pystravel)_
2. `(0.9908)` **Đà Lạt buổi tối đi đâu vừa đẹp vừa vui?** > **Chợ đêm Đà Lạt** _(vietnambooking)_
3. `(0.9903)` **Vé máy bay từ Hà Nội đi Đà Lạt GIÁ RẺ chỉ từ 998.000đ** > **Trọn bộ thông tin cần biết trước khi khởi hành Hà Nội – Đà Lạt** > **Gợi ý 4 đặc sản Đà Lạt hấp dẫn dành cho du khách từ Hà Nội** _(vietnambooking)_
4. `(0.9888)` **Ăn sáng, trưa, chiều, tối trong 3 ngày ở Đà Lạt** > Ăn sáng, trưa, chiều, tối trong 3 ngày ở Đà Lạt > Bữa tối ở Đà Lạt chắc chắn là nhiều món > 1. Nem nướng _(dalattrip)_
5. `(0.9856)` **Kinh nghiệm đi du lịch Đà Lạt mới nhất Vietnam Booking** > **Nên ăn gì khi đi du lịch Đà Lạt?** > **Bánh tráng nướng** _(vietnambooking)_

### Trả lời Gemini (`gemini-3.1-flash-lite`, 1685ms)

Chào bạn, dưới đây là những món đặc sản Đà Lạt lý tưởng để thưởng thức vào buổi tối:

*   **Bánh tráng nướng:** Được mệnh danh là món ăn vặt nổi tiếng nhất, rất hợp để thưởng thức khi dạo chơi hoặc ngồi tại quảng trường Lâm Viên trong tiết trời se lạnh [1], [5].
*   **Các món nướng tại chợ đêm:** Ngoài bánh tráng nướng, bạn có thể thưởng thức bắp nướng, khoai nướng, trứng nướng và uống sữa đậu nành nóng [2].
*   **Nem nướng:** Món ăn có phần nem thơm, béo, ăn kèm rau sống, bánh tráng và nước chấm đặc trưng [3], [4]. Đây là lựa chọn phù hợp cho bữa tối [4].
*   **Lẩu gà lá é:** Món ăn có vị thanh, cay nhẹ và mùi thơm đặc trưng của lá é, rất thích hợp để thưởng thức cùng nhóm bạn hoặc gia đình trong thời tiết lạnh [3].

*Lưu ý: Các thông tin về giá cả và địa chỉ có thể đã thay đổi theo thời gian.*

_Nguồn dùng: [1] Điểm danh 10 đặc sản Đà Lạt mùa thu tuyệt đối không thể bỏ qua | [5] Kinh nghiệm đi du lịch Đà Lạt mới nhất Vietnam Booking | [2] Đà Lạt buổi tối đi đâu vừa đẹp vừa vui? | [3] Vé máy bay từ Hà Nội đi Đà Lạt GIÁ RẺ chỉ từ 998.000đ | [4] Ăn sáng, trưa, chiều, tối trong 3 ngày ở Đà Lạt_

## 8. [luu_tru] homestay gần trung tâm giá rẻ

### Mode `naive` (embed=27.4ms, search=48.6ms)

1. `(0.6185)` **Review top 10 khách sạn Đà Lạt gần trung tâm và giá cả hợp lý** > **Khách sạn Le Garden Đà Lạt** _(vietnambooking)_
2. `(0.6135)` **Du lịch Đà Lạt tháng 8 để tận hưởng nhịp sống chậm giữa mùa sương mờ** > **5. Gợi ý 4 homestay view đẹp, lý tưởng trú mưa cho chuyến đi Đà Lạt tháng 8** _(pystravel)_
3. `(0.6065)` **Nhật Hoàng Homestay Đẹp, Tiện Lợi I Đặt Ngay Giá Tốt Hôm Nay** > Nhật Hoàng Homestay Đẹp, Tiện Lợi I Đặt Ngay Giá Tốt Hôm Nay _(vietnambooking)_
4. `(0.6062)` **Thiền viện Trúc Lâm Đà Lạt - cụm công trình phật giáo lớn** > III. Homestay Đà Lạt gần thiền viện Trúc Lâm > 2. Happy Homestay Dalat _(pystravel)_
5. `(0.6029)` **List homestay Đà Lạt giá rẻ cho 2 người tận hưởng kỳ nghỉ lãng mạn, riêng** > 6. Cú trên cây _(pystravel)_

### Mode `hybrid` (embed=26.6ms, search=81.9ms)

1. `(0.5556)` **Top 10 Homestay Đà Lạt giá rẻ có view đẹp nhất 2023** > **1. Top 10 Homestay Đà Lạt có view đẹp mà giá “cực dễ chịu”** > **1.4. CamLy Homestay Dalat** _(vietnambooking)_
2. `(0.5000)` **Review top 10 khách sạn Đà Lạt gần trung tâm và giá cả hợp lý** > **Khách sạn Le Garden Đà Lạt** _(vietnambooking)_
3. `(0.4167)` **List homestay Đà Lạt giá rẻ cho 2 người tận hưởng kỳ nghỉ lãng mạn, riêng** > 6. Cú trên cây _(pystravel)_
4. `(0.3333)` **Du lịch Đà Lạt tháng 8 để tận hưởng nhịp sống chậm giữa mùa sương mờ** > **5. Gợi ý 4 homestay view đẹp, lý tưởng trú mưa cho chuyến đi Đà Lạt tháng 8** _(pystravel)_
5. `(0.3333)` **List homestay Đà Lạt giá rẻ cho 2 người tận hưởng kỳ nghỉ lãng mạn, riêng** > 3. Bee Inn _(pystravel)_

### Mode `rerank` (embed=26.0ms, search=85.7ms, rerank=841.4ms)

1. `(0.9785)` **List homestay Đà Lạt giá rẻ cho 2 người tận hưởng kỳ nghỉ lãng mạn, riêng** > 3. Bee Inn _(pystravel)_
2. `(0.9777)` **Top 10 Homestay Đà Lạt giá rẻ có view đẹp nhất 2023** > **1. Top 10 Homestay Đà Lạt có view đẹp mà giá “cực dễ chịu”** > **1.4. CamLy Homestay Dalat** _(vietnambooking)_
3. `(0.9709)` **Review top 10 khách sạn Đà Lạt gần trung tâm và giá cả hợp lý** > **Khách sạn Le Garden Đà Lạt** _(vietnambooking)_
4. `(0.9589)` **Emotion Homestay/ Săn phòng giá rẻ tại Vietnam Booking** > Emotion Homestay/ Săn phòng giá rẻ tại Vietnam Booking _(vietnambooking)_
5. `(0.9308)` **“ĐƯA NHAU ĐI TRỐN” ở những homestay Đà Lạt giá rẻ** > **Top Homestay Đà Lạt giá rẻ được yêu thích nhất** > **2. Củi Homestay** _(vietnambooking)_

### Trả lời Gemini (`gemini-3.1-flash-lite`, 1855ms)

Dưới đây là một số homestay gần trung tâm Đà Lạt với mức giá hợp lý (Lưu ý: thông tin về giá và địa chỉ có thể đã thay đổi theo thời gian):

*   **Bee Inn:**
    *   Địa chỉ: Phường 4, TP. Đà Lạt [1].
    *   Giá phòng: 200.000 VNĐ – 500.000 VNĐ/phòng/đêm [1].
    *   Đặc điểm: Thiết kế hình tổ ong độc đáo, gần trung tâm, có vườn mận [1].
*   **Cam Ly Homestay:**
    *   Địa chỉ: 3/62 Đào Duy Từ, Phường 4, TP. Đà Lạt [2].
    *   Giá phòng tham khảo: 300.000 VNĐ/đêm [2].
    *   Đặc điểm: Cách Crazy House chưa đến 300m, gần trung tâm thành phố [2].
*   **Le Garden Đà Lạt:**
    *   Địa chỉ: 28 đường Khởi Nghĩa Bắc Sơn, Phường 10, TP. Đà Lạt [3].
    *   Giá ngày thường từ: 900.000 VNĐ [3].
    *   Đặc điểm: Cách hồ Xuân Hương khoảng 1.5km, có thể thuê lẻ phòng hoặc nguyên căn [3].
*   **Emotion Homestay:**
    *   Vị trí: Gần trung tâm, cách chợ Đà Lạt 2,2 km, quảng trường Lâm Viên 2,8 km, hồ Xuân Hương 3 km [4].
    *   Đặc điểm: Không gian yên tĩnh, có tiện nghi BBQ, cho phép mang vật nuôi và có chỗ đậu xe hơi [4].
*   **Củi Homestay:**
    *   Địa chỉ: 79 Triệu Việt Vương, TP. Đà Lạt [5].
    *   Đặc điểm: Không gian mộc mạc, bình yên, có nhiều loại phòng là các căn nhà gỗ nhỏ (1 trệt, 1 gác lửng), cho phép khách tự nấu ăn [5].

_Nguồn dùng: [1] List homestay Đà Lạt giá rẻ cho 2 người tận hưởng kỳ nghỉ lãng mạn, riêng | [2] Top 10 Homestay Đà Lạt giá rẻ có view đẹp nhất 2023 | [3] Review top 10 khách sạn Đà Lạt gần trung tâm và giá cả hợp lý | [4] Emotion Homestay| Săn phòng giá rẻ tại Vietnam Booking | [5] “ĐƯA NHAU ĐI TRỐN” ở những homestay Đà Lạt giá rẻ_

## 9. [tam_linh] Thiền viện Trúc Lâm đi thế nào

### Mode `naive` (embed=17.0ms, search=46.2ms)

1. `(0.6596)` **Thiền viện Trúc Lâm Đà Lạt - cụm công trình phật giáo lớn** > IV. Các lưu ý khi đến với Trúc Lâm thiền viện _(pystravel)_
2. `(0.6530)` **Thiền viện Trúc Lâm Đà Lạt - cụm công trình phật giáo lớn** > II. Đường lên thiền viện Đà Lạt như thế nào? _(pystravel)_
3. `(0.6504)` **Top 50+ Địa Điểm Du Lịch Đà Lạt Đẹp và Đang HOT** > **Những địa điểm du lịch tâm linh nổi tiếng ở Đà Lạt** > **Thiền viện Trúc Lâm**: _(vietnambooking)_
4. `(0.6420)` **Đà Lạt tháng 3 đẹp như mơ. Còn chần chừ gì nữa? Lên đường ngay thôi!** > **III. Đến Đà Lạt đi những đâu?** > **1. Thiền viện Trúc Lâm** _(pystravel)_
5. `(0.6358)` **Thiền viện Trúc Lâm Đà Lạt - cụm công trình phật giáo lớn** > Thiền viện Trúc Lâm Đà Lạt - cụm công trình phật giáo lớn _(pystravel)_

### Mode `hybrid` (embed=25.9ms, search=85.5ms)

1. `(0.8333)` **Thiền viện Trúc Lâm Đà Lạt - cụm công trình phật giáo lớn** > II. Đường lên thiền viện Đà Lạt như thế nào? _(pystravel)_
2. `(0.5909)` **Thiền viện Trúc Lâm Đà Lạt - cụm công trình phật giáo lớn** > IV. Các lưu ý khi đến với Trúc Lâm thiền viện _(pystravel)_
3. `(0.5333)` **Đà Lạt tháng 3 đẹp như mơ. Còn chần chừ gì nữa? Lên đường ngay thôi!** > **III. Đến Đà Lạt đi những đâu?** > **1. Thiền viện Trúc Lâm** _(pystravel)_
4. `(0.3750)` **Top 50+ Địa Điểm Du Lịch Đà Lạt Đẹp và Đang HOT** > **Những địa điểm du lịch tâm linh nổi tiếng ở Đà Lạt** > **Thiền viện Trúc Lâm**: _(vietnambooking)_
5. `(0.3250)` **Thiền viện Trúc Lâm Đà Lạt - cụm công trình phật giáo lớn** > I. Giới thiệu về thiền viện Đà Lạt > 3. Sơ đồ thiền viện Trúc Lâm Đà Lạt _(pystravel)_

### Mode `rerank` (embed=17.3ms, search=85.9ms, rerank=853.1ms)

1. `(0.9917)` **Thiền viện Trúc Lâm Đà Lạt - cụm công trình phật giáo lớn** > II. Đường lên thiền viện Đà Lạt như thế nào? _(pystravel)_
2. `(0.9802)` **Đà Lạt tháng 3 đẹp như mơ. Còn chần chừ gì nữa? Lên đường ngay thôi!** > **III. Đến Đà Lạt đi những đâu?** > **1. Thiền viện Trúc Lâm** _(pystravel)_
3. `(0.9497)` **Thiền viện Trúc Lâm Đà Lạt - cụm công trình phật giáo lớn** > IV. Các lưu ý khi đến với Trúc Lâm thiền viện _(pystravel)_
4. `(0.9491)` **Trải nghiệm du lịch Đà Lạt Nha Trang thú vị và đáng nhớ** > **4. Những điểm du lịch Đà Lạt Nha Trang thú vị** > **4.2. Điểm check-in Đà Lạt siêu đẹp** > **Thiền viện Trúc Lâm** _(pystravel)_
5. `(0.9399)` **Trải nghiệm du lịch Đà Lạt Nha Trang thú vị và đáng nhớ** > **4. Những điểm du lịch Đà Lạt Nha Trang thú vị** > **4.2. Điểm check-in Đà Lạt siêu đẹp** > **Thiền viện Trúc Lâm** _(pystravel)_

### Trả lời Gemini (`gemini-3.1-flash-lite`, 1146ms)

Để di chuyển đến Thiền viện Trúc Lâm, bạn có thể lựa chọn các cách sau:

*   **Di chuyển bằng đường bộ:** Từ trung tâm thành phố, bạn đi qua cầu Ông Đạo, rẽ trái vào đường Trần Quốc Toản, đi thẳng đến đường 3 tháng 4, tiếp tục đi thẳng đến đèo Prenn và rẽ phải ở đoạn giữa đèo để đến thiền viện [1]. Lưu ý đường lên thiền viện khá dốc và nguy hiểm, nên đi theo lối vòng phía sau để đảm bảo an toàn [3].
*   **Di chuyển bằng cáp treo:** Bạn có thể sử dụng hệ thống cáp treo nối thẳng đến thiền viện [1].
    *   Giá vé một chiều: 50.000 VNĐ/người [1].
    *   Giá vé khứ hồi: 70.000 VNĐ/người [1].

*Lưu ý: Thông tin về giá vé có thể đã thay đổi theo thời gian.*

_Nguồn dùng: [1] Thiền viện Trúc Lâm Đà Lạt - cụm công trình phật giáo lớn | [3] Thiền viện Trúc Lâm Đà Lạt - cụm công trình phật giáo lớn_

## 10. [mua_hoa] tháng 11 Đà Lạt có hoa gì

### Mode `naive` (embed=17.0ms, search=45.5ms)

1. `(0.7286)` **Khám phá 3 loài hoa làm nên vẻ đẹp cho du lịch Đà Lạt tháng 11** > **Khám phá những hương sắc đặc trưng của đi Đà Lạt tháng 11** > **Hoa dã quỳ** _(vietnambooking)_
2. `(0.7234)` **Ưu đãi vé máy bay đi Đà Lạt tháng 11 từ 49.000Đ** > **NHỮNG LÝ DO BẠN NÊN ĐẶT VÉ MÁY BAY ĐI ĐÀ LẠT THÁNG 11** > **Vô vàn loài hoa khoe sắc** _(vietnambooking)_
3. `(0.7104)` **Thời tiết Đà Lạt tháng 11 ra sao? Đà Lạt tháng 11 có gì mà khiến du khách ngẩn ngơ?** > **2. Đà Lạt tháng 11 có trải nghiệm gì đặc sắc hấp dẫn du khách?** > **2.2. Chiêm ngưỡng sắc hoa Đà Lạt tháng 11** > **2.2.2. Check-in cánh đồng hoa cải trắng, cỏ hồng Đà Lạt tháng 11** _(pystravel)_
4. `(0.7097)` **Thời tiết Đà Lạt tháng 11 ra sao? Đà Lạt tháng 11 có gì mà khiến du khách ngẩn ngơ?** > **2. Đà Lạt tháng 11 có trải nghiệm gì đặc sắc hấp dẫn du khách?** > **2.2. Chiêm ngưỡng sắc hoa Đà Lạt tháng 11** > **2.2.3. Lạc bước vào cánh đồng hoa tam giác mạch** _(pystravel)_
5. `(0.7066)` **Thời tiết Đà Lạt tháng 11 ra sao? Đà Lạt tháng 11 có gì mà khiến du khách ngẩn ngơ?** > **2. Đà Lạt tháng 11 có trải nghiệm gì đặc sắc hấp dẫn du khách?** > **2.2. Chiêm ngưỡng sắc hoa Đà Lạt tháng 11** > **2.2.1. Ngắm nhìn hoa dã quỳ rực rỡ khi du lịch Đà Lạt tháng 11** _(pystravel)_

### Mode `hybrid` (embed=16.5ms, search=89.7ms)

1. `(0.5833)` **Thời tiết Đà Lạt tháng 11 ra sao? Đà Lạt tháng 11 có gì mà khiến du khách ngẩn ngơ?** > **2. Đà Lạt tháng 11 có trải nghiệm gì đặc sắc hấp dẫn du khách?** > **2.2. Chiêm ngưỡng sắc hoa Đà Lạt tháng 11** > **2.2.2. Check-in cánh đồng hoa cải trắng, cỏ hồng Đà Lạt tháng 11** _(pystravel)_
2. `(0.5714)` **Thời tiết Đà Lạt tháng 11 ra sao? Đà Lạt tháng 11 có gì mà khiến du khách ngẩn ngơ?** > **2. Đà Lạt tháng 11 có trải nghiệm gì đặc sắc hấp dẫn du khách?** > **2.2. Chiêm ngưỡng sắc hoa Đà Lạt tháng 11** > **2.2.1. Ngắm nhìn hoa dã quỳ rực rỡ khi du lịch Đà Lạt tháng 11** _(pystravel)_
3. `(0.5000)` **Khám phá 3 loài hoa làm nên vẻ đẹp cho du lịch Đà Lạt tháng 11** > **Khám phá những hương sắc đặc trưng của đi Đà Lạt tháng 11** > **Hoa dã quỳ** _(vietnambooking)_
4. `(0.3333)` **Ưu đãi vé máy bay đi Đà Lạt tháng 11 từ 49.000Đ** > **NHỮNG LÝ DO BẠN NÊN ĐẶT VÉ MÁY BAY ĐI ĐÀ LẠT THÁNG 11** > **Vô vàn loài hoa khoe sắc** _(vietnambooking)_
5. `(0.3250)` **Thời tiết Đà Lạt tháng 11 ra sao? Đà Lạt tháng 11 có gì mà khiến du khách ngẩn ngơ?** > **2. Đà Lạt tháng 11 có trải nghiệm gì đặc sắc hấp dẫn du khách?** > **2.2. Chiêm ngưỡng sắc hoa Đà Lạt tháng 11** > **2.2.3. Lạc bước vào cánh đồng hoa tam giác mạch** _(pystravel)_

### Mode `rerank` (embed=17.2ms, search=91.8ms, rerank=626.2ms)

1. `(0.9995)` **Thời tiết Đà Lạt tháng 11 ra sao? Đà Lạt tháng 11 có gì mà khiến du khách ngẩn ngơ?** > **2. Đà Lạt tháng 11 có trải nghiệm gì đặc sắc hấp dẫn du khách?** > **2.2. Chiêm ngưỡng sắc hoa Đà Lạt tháng 11** > **2.2.2. Check-in cánh đồng hoa cải trắng, cỏ hồng Đà Lạt tháng 11** _(pystravel)_
2. `(0.9991)` **Thời tiết Đà Lạt tháng 11 ra sao? Đà Lạt tháng 11 có gì mà khiến du khách ngẩn ngơ?** > **2. Đà Lạt tháng 11 có trải nghiệm gì đặc sắc hấp dẫn du khách?** > **2.2. Chiêm ngưỡng sắc hoa Đà Lạt tháng 11** > **2.2.1. Ngắm nhìn hoa dã quỳ rực rỡ khi du lịch Đà Lạt tháng 11** _(pystravel)_
3. `(0.9988)` **Ưu đãi vé máy bay đi Đà Lạt tháng 11 từ 49.000Đ** > **NHỮNG LÝ DO BẠN NÊN ĐẶT VÉ MÁY BAY ĐI ĐÀ LẠT THÁNG 11** > **Vô vàn loài hoa khoe sắc** _(vietnambooking)_
4. `(0.9987)` **Thời tiết Đà Lạt tháng 11 ra sao? Đà Lạt tháng 11 có gì mà khiến du khách ngẩn ngơ?** > **2. Đà Lạt tháng 11 có trải nghiệm gì đặc sắc hấp dẫn du khách?** > **2.2. Chiêm ngưỡng sắc hoa Đà Lạt tháng 11** > **2.2.3. Lạc bước vào cánh đồng hoa tam giác mạch** _(pystravel)_
5. `(0.9986)` **Thời tiết Đà Lạt tháng 11 ra sao? Đà Lạt tháng 11 có gì mà khiến du khách ngẩn ngơ?** > **2. Đà Lạt tháng 11 có trải nghiệm gì đặc sắc hấp dẫn du khách?** > **2.2. Chiêm ngưỡng sắc hoa Đà Lạt tháng 11** > **2.2.3. Lạc bước vào cánh đồng hoa tam giác mạch** _(pystravel)_

### Trả lời Gemini (`gemini-3.1-flash-lite`, 1297ms)

Tháng 11 là thời điểm Đà Lạt có nhiều loài hoa nở rộ, cụ thể như sau:

*   **Hoa dã quỳ:** Tháng 11 là thời điểm đẹp nhất trong năm để ngắm hoa dã quỳ nở rộ, phủ kín các triền đồi và dọc các cung đường như đường đi Tà Nung, đoạn Cam Ly - Vạn Thành hay khu vực Tu Tra (Đơn Dương) [2], [3].
*   **Hoa cải trắng:** Những cánh đồng hoa cải trắng bắt đầu nở rộ, phủ kín cả một vùng đất trời. Các điểm ngắm hoa nổi tiếng bao gồm cánh đồng hoa Tà Nung và xã Tu Tra [1], [3].
*   **Hoa cỏ hồng:** Đây là một trong những "đặc sản" thiên nhiên của Đà Lạt vào tháng 11 [1].
*   **Hoa tam giác mạch:** Cũng là một trong những loài hoa thu hút du khách ghé thăm Đà Lạt vào tháng 11 [3].

*Lưu ý: Thông tin về các mùa hoa có thể thay đổi theo thời gian.*

_Nguồn dùng: [2] Thời tiết Đà Lạt tháng 11 ra sao? Đà Lạt tháng 11 có gì mà khiến du khách ngẩn ngơ? | [3] Ưu đãi vé máy bay đi Đà Lạt tháng 11 từ 49.000Đ | [1] Thời tiết Đà Lạt tháng 11 ra sao? Đà Lạt tháng 11 có gì mà khiến du khách ngẩn ngơ?_

## 11. [di_chuyen] từ Sài Gòn đi Đà Lạt bằng gì

### Mode `naive` (embed=17.6ms, search=46.8ms)

1. `(0.7115)` **Kinh nghiệm đi du lịch Đà Lạt mới nhất Vietnam Booking** > **Chọn phương tiện di chuyển lên Đà Lạt** > **Xe khách** _(vietnambooking)_
2. `(0.7083)` **Du lịch Đà Lạt từ A đến Z** > **Phương tiện di chuyển khi du lịch Đà Lạt** > **Xe khách** _(vietnambooking)_
3. `(0.7063)` **Kinh nghiệm du lịch bụi Đà Lạt đầy đủ tiết kiệm chi phí** > **Phương tiện di chuyển** > **Di chuyển đến Đà Lạt** _(vietnambooking)_
4. `(0.7051)` **Kinh nghiệm du lịch Đà Lạt tự túc 2021** > Kinh nghiệm du lịch Đà Lạt tự túc 2021 > Kinh nghiệm du lịch Đà Lạt tự túc 2021 > **Du lịch Đà Lạt di chuyển bằng Ô Tô** _(dalat_travel)_
5. `(0.7043)` **Top những nhà xe đi Đà Lạt từ các thành phố lớn!** > **1. Xe đi Đà Lạt từ Sài Gòn** > **1.1. Xe đi Đà Lạt giường nằm Phương Trang** _(vietnambooking)_

### Mode `hybrid` (embed=17.3ms, search=89.5ms)

1. `(0.5000)` **Kinh nghiệm đi du lịch Đà Lạt mới nhất Vietnam Booking** > **Chọn phương tiện di chuyển lên Đà Lạt** > **Xe khách** _(vietnambooking)_
2. `(0.5000)` **Vé máy bay Đà Lạt đi Sài Gòn (TP.HCM) giá tốt** > **Câu hỏi thường gặp khi đặt vé máy bay Đà Lạt Sài Gòn** > **Sân bay Liên Khương tạm đóng cửa sửa chữa thì di chuyển từ Đà Lạt về Sài Gòn thế nào?** _(vietnambooking)_
3. `(0.3333)` **Du lịch Đà Lạt từ A đến Z** > **Phương tiện di chuyển khi du lịch Đà Lạt** > **Xe khách** _(vietnambooking)_
4. `(0.3333)` **Vé máy bay Vietjet Air Đà Lạt đi Sài Gòn giá chỉ từ 199.000Đ** > **Những quán cà phê mang phong cách "retro" giữa lòng thành phố náo nhiệt** _(vietnambooking)_
5. `(0.2667)` **Top những nhà xe đi Đà Lạt từ các thành phố lớn!** > **1. Xe đi Đà Lạt từ Sài Gòn** > **1.1. Xe đi Đà Lạt giường nằm Phương Trang** _(vietnambooking)_

### Mode `rerank` (embed=17.5ms, search=94.6ms, rerank=639.5ms)

1. `(0.9918)` **Lịch trình đi Đà Lạt chi tiết mùa phượng tím** > **Lịch trình đi du lịch Đà Lạt 3 ngày 3 đêm tiết kiệm, chơi thỏa thích** > **Đêm đầu tiên** _(vietnambooking)_
2. `(0.9911)` **Vé máy bay Đà Lạt đi Sài Gòn (TP.HCM) giá tốt** > **Câu hỏi thường gặp khi đặt vé máy bay Đà Lạt Sài Gòn** > **Sân bay Liên Khương tạm đóng cửa sửa chữa thì di chuyển từ Đà Lạt về Sài Gòn thế nào?** _(vietnambooking)_
3. `(0.9906)` **Trọn bộ "bí kíp" du lịch Đà Lạt** > Trọn bộ "bí kíp" du lịch Đà Lạt _(pystravel)_
4. `(0.9905)` **Top những nhà xe đi Đà Lạt từ các thành phố lớn!** > **1. Xe đi Đà Lạt từ Sài Gòn** > **1.4. Xe giường đôi Thành Bưởi limousine Sài Gòn đi Đà Lạt** _(vietnambooking)_
5. `(0.9887)` **Kinh nghiệm du lịch Đà Lạt tự túc 4 ngày 3 đêm oanh tạc** > **Phương tiện di chuyển khi đi Đà Lạt tự túc** > **Di chuyển đến Đà Lạt** _(vietnambooking)_

### Trả lời Gemini (`gemini-3.1-flash-lite`, 1614ms)

Để di chuyển từ Sài Gòn đi Đà Lạt, bạn có thể lựa chọn các phương tiện sau:

*   **Xe khách:** Đây là phương tiện phổ biến, bao gồm các hãng như Phương Trang, Thành Bưởi, Mai Linh hoặc các hãng xe tại bến xe Miền Đông [1], [5].
    *   Tần suất: Các chuyến xe chạy liên tục, cách nhau từ 30 phút đến 1 tiếng [3], [5].
    *   Giá vé: Dao động khoảng 200.000 VNĐ – 230.000 VNĐ/chiều [1], [3], [5].
*   **Xe Open Bus:** Các hãng nổi tiếng bao gồm Phương Trang, Kim Travel, Hạnh Café, Sinh Tourist, T.M. Brother’s Café với giá vé từ 150.000 VNĐ đến 200.000 VNĐ/người [3].
*   **Lưu ý:** Trong trường hợp sân bay Liên Khương tạm đóng cửa, bạn có thể chọn xe khách giường nằm/limousine (mất khoảng 6 – 8 tiếng) hoặc bay đến Cam Ranh (Nha Trang) rồi đi xe trung chuyển lên Đà Lạt [2].

*Lưu ý: Thông tin về giá vé, lịch trình và dịch vụ có thể đã thay đổi theo thời gian.*

_Nguồn dùng: [1] Lịch trình đi Đà Lạt chi tiết mùa phượng tím | [5] Kinh nghiệm du lịch Đà Lạt tự túc 4 ngày 3 đêm oanh tạc | [3] Trọn bộ "bí kíp" du lịch Đà Lạt | [2] Vé máy bay Đà Lạt đi Sài Gòn (TP.HCM) giá tốt_

## 12. [ngoai_pham_vi] Phú Quốc nên ăn gì

### Mode `naive` (embed=16.8ms, search=45.9ms)

1. `(0.5107)` **Artichoke stewed pork soup, the speciality of the flower city** > Artichoke stewed pork soup, the speciality of the flower city > Artichoke is a high quality vegetable of high nutritional value _(dalattrip)_
2. `(0.5070)` **Unique flower dishes in Dalat** > Unique flower dishes in Dalat > Towards the true value from natural aroma _(dalattrip)_
3. `(0.4983)` **Dalat Fruits** > Dalat Fruits > PERSIMMON _(dalattrip)_
4. `(0.4966)` **Dalat avocado ice-cream – a must-try delicious dish when coming to Dalat** > Dalat avocado ice-cream – a must-try delicious dish when coming to Dalat > Dalat avocado ice-cream – Phung shop > Review Phung avocado ice-cream shop > Other dishes of Phung shop _(dalattrip)_
5. `(0.4928)` **Dalat’s Avocados and some its usages** > Dalat’s Avocados and some its usages > Dalat is the land for many kinds of avocados _(dalattrip)_

### Mode `hybrid` (embed=16.8ms, search=82.0ms)

1. `(0.5000)` **Artichoke stewed pork soup, the speciality of the flower city** > Artichoke stewed pork soup, the speciality of the flower city > Artichoke is a high quality vegetable of high nutritional value _(dalattrip)_
2. `(0.5000)` **TOUR ĐÀ LẠT - PHÚ QUỐC - HÀ TIÊN - CẦN THƠ - Tour Đà lạt** > TOUR ĐÀ LẠT – PHÚ QUỐC – HÀ TIÊN – CẦN THƠ > TOUR ĐÀ LẠT – PHÚ QUỐC – HÀ TIÊN – CẦN THƠ > BẢNG GIÁ TOUR TIÊU CHUẨN 3 SAO: _(dalat_travel)_
3. `(0.3333)` **Unique flower dishes in Dalat** > Unique flower dishes in Dalat > Towards the true value from natural aroma _(dalattrip)_
4. `(0.3333)` **ĐÀ LẠT - PHÚ QUỐC - HÀ TIÊN - CÀ MAU - CẦN THƠ - Tour Đà lạt** > ĐÀ LẠT – PHÚ QUỐC – HÀ TIÊN – CÀ MAU – CẦN THƠ > ĐÀ LẠT – PHÚ QUỐC – HÀ TIÊN – CÀ MAU – CẦN THƠ > BÀNG GIÁ TOUR TIÊU CHUẨN HOTEL 3 SAO: _(dalat_travel)_
5. `(0.2500)` **Dalat Fruits** > Dalat Fruits > PERSIMMON _(dalattrip)_

### Mode `rerank` (embed=18.2ms, search=83.0ms, rerank=950.6ms)

1. `(0.0962)` **Kinh nghiệm khi đi tour du lịch Đà Lạt cho gia đình 2024** > **Đi tour du lịch Đà Lạt cho gia đình nên ăn gì?** > **4. Bánh tráng nướng** _(vietnambooking)_
2. `(0.0830)` **TOUR ĐÀ LẠT - PHÚ QUỐC - HÀ TIÊN - CẦN THƠ - Tour Đà lạt** > TOUR ĐÀ LẠT – PHÚ QUỐC – HÀ TIÊN – CẦN THƠ > TOUR ĐÀ LẠT – PHÚ QUỐC – HÀ TIÊN – CẦN THƠ > BẢNG GIÁ TOUR TIÊU CHUẨN 3 SAO: _(dalat_travel)_
3. `(0.0808)` **ĐÀ LẠT - PHÚ QUỐC - HÀ TIÊN - CÀ MAU - CẦN THƠ - Tour Đà lạt** > ĐÀ LẠT – PHÚ QUỐC – HÀ TIÊN – CÀ MAU – CẦN THƠ > ĐÀ LẠT – PHÚ QUỐC – HÀ TIÊN – CÀ MAU – CẦN THƠ > BÀNG GIÁ TOUR TIÊU CHUẨN HOTEL 3 SAO: _(dalat_travel)_
4. `(0.0668)` **Kinh nghiệm khi đi tour du lịch Đà Lạt cho gia đình 2024** > **Đi tour du lịch Đà Lạt cho gia đình nên ăn gì?** > **1. Lẩu** _(vietnambooking)_
5. `(0.0553)` **TOUR ĐÀ LẠT - PHÚ QUỐC - HÀ TIÊN - CẦN THƠ - Tour Đà lạt** > TOUR ĐÀ LẠT – PHÚ QUỐC – HÀ TIÊN – CẦN THƠ > TOUR ĐÀ LẠT – PHÚ QUỐC – HÀ TIÊN – CẦN THƠ > BẢNG GIÁ TOUR TIÊU CHUẨN 3 SAO: _(dalat_travel)_

### Trả lời Gemini (`gemini-3.1-flash-lite`, 1106ms)

Xin chào, tôi là TripBot. Về câu hỏi của bạn, các nguồn tài liệu được cung cấp chỉ tập trung vào thông tin du lịch tại Đà Lạt và các chương trình tour kết hợp, không có thông tin chi tiết về các món ăn cụ thể tại Phú Quốc.

Do đó, tôi không đủ thông tin để trả lời câu hỏi này.

*Lưu ý: Thông tin về giá cả, dịch vụ trong các nguồn tài liệu có thể đã thay đổi theo thời gian.*

## Tổng hợp độ trễ trung bình

| Mode | embed_ms | search_ms | rerank_ms | tổng truy xuất (ms) |
|---|---:|---:|---:|---:|
| `naive` | 1357.4 | 466.5 | 0.0 | 1823.9 |
| `hybrid` | 18.8 | 87.0 | 0.0 | 105.8 |
| `rerank` | 17.7 | 89.1 | 1388.2 | 1495.0 |
