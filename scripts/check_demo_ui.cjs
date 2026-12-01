// Replays employee conversations on the running local Streamlit UI with a fresh browser session per case.
const fs = require("node:fs/promises");
const path = require("node:path");
const {performance} = require("node:perf_hooks");
const {chromium} = require("playwright");

const leaveAndInsurance = {
  question: "Quy định về số ngày nghỉ phép năm và chế độ bảo hiểm xã hội?",
  phrases: ["12 ngày làm việc", "14 ngày làm việc", "16 ngày làm việc", "5 năm", "tỷ lệ",
    "BHXH bắt buộc", "ốm đau", "BHXH tự nguyện", "trợ cấp thai sản", "tai nạn lao động"],
  articles: [113, 114, 66, 4],
  exactArticles: true,
  forbidden: ["1995", "2023", "Hợp đồng lao động là", "Điều 13", "Nghị định 158/2025"],
  headings: ["1. Số ngày nghỉ phép năm", "2. Các chế độ bảo hiểm xã hội"],
};

const conversations = [
  {
    name: "Phân biệt thời điểm nhận lương hưu với cách tính tuổi hưu",
    turns: [{question: "Tôi đang đóng BHXH bắt buộc và đã biết thời điểm nghỉ hưu. Tôi bắt đầu nhận lương hưu trong tháng đủ tuổi hay từ tháng kế tiếp?",
      phrases: ["tháng liền kề sau tháng đủ tuổi", "tháng liền kề sau tháng chấm dứt hợp đồng"],
      forbidden: ["bạn cho biết giới tính", "tháng và năm sinh"], articles: [69, 15], exactArticles: true}],
  },
  {
    name: "Thai sản của người chăm con khi mẹ qua đời",
    turns: [{question: "Nếu mẹ tham gia BHXH bắt buộc và qua đời sau khi sinh, người cha có được nghỉ hưởng thời gian thai sản còn lại của mẹ không?",
      phrases: ["thời gian thai sản còn lại của mẹ", "đến khi con đủ 6 tháng", "ngày nghỉ hằng tuần"], articles: [53], exactArticles: true}],
  },
  {
    name: "BHXH khi hai bên gọi thỏa thuận là hợp đồng cộng tác viên",
    turns: [{question: "Tôi ký hợp đồng cộng tác viên, được trả lương và chịu sự quản lý của công ty. Tôi có phải tham gia BHXH bắt buộc không?",
      phrases: ["công việc thực tế", "từ đủ 1 tháng", "không trọn thời gian"], articles: [13, 2], exactArticles: true}],
  },
  {
    name: "Quyền nghỉ khi bị cưỡng bức trong thời gian làm việc ở nước ngoài",
    turns: [{question: "Bà Hạnh đang ở nước ngoài có quyền đơn phương chấm dứt hợp đồng khi bị cưỡng bức lao động không?",
      phrases: ["người lao động Việt Nam", "có quyền đơn phương chấm dứt hợp đồng", "cưỡng bức"], articles: [6],
      exactArticles: true, forbidden: ["cho biết thời gian", "45 ngày", "30 ngày"]}],
  },
  {
    name: "Thời hạn của giấy tờ trong hồ sơ cấp phép",
    turns: [{question: "Để xin giấy phép lao động, phiếu lý lịch tư pháp được cấp cách ngày nộp hồ sơ tối đa bao lâu?",
      phrases: ["6 tháng", "liên thông"], articles: [18, 6], exactArticles: true, forbidden: ["60 ngày", "10 ngày"]}],
  },
  {
    name: "Đơn phương nghỉ việc và yêu cầu duyệt đơn",
    turns: [{question: "Tôi làm theo hợp đồng không xác định thời hạn. Tôi muốn đơn phương nghỉ việc, có phải chờ giám đốc duyệt đơn không?",
      phrases: ["không cần nêu lý do hay chờ giám đốc", "45 ngày"], articles: [35], forbidden: ["đánh đập", "hành hung"]}],
  },
  {
    name: "Phạm vi kiểm định của đơn vị sử dụng thiết bị",
    turns: [{question: "Công ty may dùng thiết bị nghiêm ngặt có được tự tuyên bố đạt kiểm định khi không có chức năng kiểm định không?",
      phrases: ["không được tự công nhận", "giấy chứng nhận", "tổ chức đủ điều kiện"], articles: [31, 32], exactArticles: true}],
  },
  {
    name: "Quyền nhận phương tiện bảo vệ cá nhân",
    turns: [{question: "Doanh nghiệp có phải cấp miễn phí phương tiện bảo vệ cá nhân cho người làm việc có yếu tố nguy hiểm không?",
      phrases: ["cấp miễn phí", "hướng dẫn và giám sát"], articles: [23], exactArticles: true}],
  },
  {
    name: "Đánh giá rủi ro trong xưởng",
    turns: [{question: "Doanh nghiệp cần đánh giá và kiểm soát yếu tố nguy hiểm, yếu tố có hại ở xưởng theo nguyên tắc nào?",
      phrases: ["kiểm soát thường xuyên", "lưu hồ sơ", "công khai"], articles: [18, 3], forbidden: ["hành hung", "đánh đập", "50 đến 75 triệu"]}],
  },
  {
    name: "Chuyển hiện vật thành tiền lương",
    turns: [{question: "Công ty muốn trả bằng tiền thay cho bồi dưỡng bằng hiện vật. Làm như vậy được không?",
      phrases: ["phải cấp hiện vật", "cấm trả tiền thay"], articles: [12, 5], forbidden: ["không được đề cập"]}],
  },
  {
    name: "Phân biệt trợ cấp của quỹ với tiền công ty chi trả",
    turns: [{question: "Sau khi mắc bệnh nghề nghiệp tôi suy giảm 45% khả năng lao động. Tôi hưởng trợ cấp theo hình thức nào?",
      phrases: ["trợ cấp hằng tháng", "danh mục"], articles: [49, 46], exactArticles: true, forbidden: ["chi phí y tế", "Lưu ý đối chiếu bắt buộc"]}],
  },
  {
    name: "Nguy cơ trước tai nạn và quyền rời nơi làm việc",
    turns: [{question: "Khi thấy rõ nguy cơ tai nạn đe dọa tính mạng, quản đốc có được ép tôi tiếp tục làm việc không?",
      phrases: ["không được ép", "báo ngay", "trả đủ lương"], articles: [6, 7, 19], forbidden: ["bồi thường"]}],
  },
  {
    name: "Mức suy giảm do bệnh nghề nghiệp hưởng từ quỹ chung",
    turns: [{question: "Tôi mắc bệnh nghề nghiệp. Mức suy giảm tối thiểu để hưởng từ Quỹ bảo hiểm tai nạn lao động, bệnh nghề nghiệp là bao nhiêu?",
      phrases: ["5%", "danh mục", "chính bệnh đó"], articles: [46], exactArticles: true}],
  },
  {
    name: "Phân nhóm an toàn theo bản đã sửa đổi",
    turns: [{question: "Người trực tiếp giám sát an toàn tại nơi làm việc thuộc nhóm huấn luyện nào?",
      phrases: ["nhóm 2", "Nghị định 140/2018"], articles: [17], exactArticles: true}],
  },
  {
    name: "Thông báo đình công theo cơ quan hiện hành",
    turns: [{question: "Thời hạn báo trước việc đình công cho cơ quan nhà nước là bao lâu?",
      phrases: ["05 ngày làm việc", "cấp xã", "lĩnh vực nội vụ"], forbidden: ["loại hợp đồng", "cấp huyện"],
      articles: [68, 202], exactArticles: true}],
  },
  {
    name: "Nghĩa vụ chứng minh tại Tòa án lao động",
    turns: [{question: "Khi người lao động khởi kiện công ty vì bị sa thải thì ai có nghĩa vụ chứng minh?",
      phrases: ["yêu cầu khởi kiện", "công ty có nghĩa vụ chứng minh", "đang lưu giữ", "chứng minh lỗi"],
      articles: [91, 122], exactArticles: true}],
  },
  {
    name: "Trọng tài sau hòa giải tranh chấp tập thể về lợi ích",
    turns: [{question: "Hòa giải không thành trong tranh chấp tập thể về lợi ích thì bên người lao động còn quyền gì?",
      phrases: ["hai bên đồng thuận", "là bên tranh chấp", "Hội đồng đang giải quyết"], articles: [196, 197, 200]}],
  },
  {
    name: "Thời hạn của giấy phép lao động được cấp lại",
    turns: [{question: "Thời hạn ghi trên giấy phép lao động cấp lại thế nào?",
      phrases: ["trừ đi thời gian", "đã làm việc"], articles: [26], exactArticles: true}],
  },
  {
    name: "Nguyên tắc khi thương lượng",
    turns: [{question: "Nguyên tắc thương lượng tập thể được pháp luật quy định như thế nào?",
      phrases: ["tự nguyện", "hợp tác", "thiện chí", "bình đẳng", "công khai", "minh bạch"], articles: [66],
      exactArticles: true, forbidden: ["theo các điểm sau"]}],
  },
  {
    name: "Lựa chọn nội dung thương lượng",
    turns: [{question: "Nội dung thương lượng tập thể bao gồm những vấn đề chính nào?",
      phrases: ["lựa chọn một hoặc một số", "bữa ăn", "nghỉ giữa ca", "bình đẳng giới", "một hoặc các bên quan tâm"],
      articles: [67], exactArticles: true}],
  },
  {
    name: "Phân biệt thời hạn thống nhất lịch và mở phiên",
    turns: [{question: "Quy trình tổ chức phiên họp thương lượng tập thể được tiến hành như thế nào?",
      phrases: ["07 ngày làm việc", "thỏa thuận về địa điểm", "không được quá 30 ngày", "90 ngày", "bí mật công nghệ", "lập biên bản"],
      forbidden: ["phải tổ chức phiên họp trong thời hạn 7 ngày"], articles: [70], exactArticles: true}],
  },
  {
    name: "Hồ sơ có người phụ trách và quyền lập tổ chức đại diện",
    turns: [{question: "Trong hồ sơ do An phụ trách, phát sinh tình huống độc lập: Người lao động có quyền thành lập, gia nhập và hoạt động trong tổ chức đại diện người lao động không?",
      phrases: ["có quyền thành lập", "không được yêu cầu"], forbidden: ["không thuộc phạm vi"], articles: [170, 175], exactArticles: true}],
  },
  {
    name: "Bảo vệ người trong ban lãnh đạo khi chấm dứt hợp đồng",
    turns: [{question: "Quy trình lấy ý kiến của tổ chức đại diện khi người sử dụng lao động đơn phương chấm dứt HĐLĐ?",
      phrases: ["là thành viên ban lãnh đạo", "thỏa thuận bằng văn bản", "sau 30 ngày"], articles: [177], exactArticles: true}],
  },
  {
    name: "Phân biệt đề nghị với nghỉ khi hỏi giờ làm",
    turns: [{question: "Đề nghị cho biết thời giờ làm việc bình thường tối đa là bao nhiêu giờ trong một ngày và trong một tuần?",
      phrases: ["8 giờ", "10 giờ", "48 giờ"], forbidden: ["nghỉ ít nhất 24 giờ"], articles: [105], exactArticles: true}],
  },
  {
    name: "Đăng ký lao động ngoài nhóm BHXH bắt buộc",
    turns: [{question: "Tôi đang có việc làm và không thuộc diện BHXH bắt buộc. Tôi có phải đăng ký lao động riêng không?",
      phrases: ["01/01/2027", "VNeID"], forbidden: ["01/07/2026"], articles: [3, 6, 25], exactArticles: true}],
  },
  {
    name: "Số tháng trợ cấp theo thời gian đóng BHTN",
    turns: [{question: "Đã đóng BHTN được 49 tháng thì tôi được hưởng trợ cấp thất nghiệp trong bao nhiêu tháng?",
      phrases: ["4 tháng trợ cấp thất nghiệp", "tối đa là 12 tháng"], articles: [39], exactArticles: true}],
  },
  {
    name: "Giấy tờ khi đề nghị trợ cấp thất nghiệp",
    turns: [{question: "Tôi cần chuẩn bị những giấy tờ nào để nộp hồ sơ hưởng trợ cấp thất nghiệp?",
      phrases: ["Mẫu số 10", "quyết định thôi việc", "Sổ BHXH", "Cổng Dịch vụ công Quốc gia"], articles: [14], exactArticles: true}],
  },
  {
    name: "BHTN theo thời hạn thực tế của hợp đồng",
    turns: [{question: "Tôi ký hợp đồng lao động 2 tháng thì phải tham gia BHTN hay phải từ đủ 3 tháng mới phải tham gia?",
      phrases: ["điều kiện về thời hạn", "bạn thuộc diện tham gia BHTN", "từ đủ 1 tháng", "lương tháng bằng hoặc cao hơn", "người giúp việc gia đình"],
      forbidden: ["phải từ đủ 3 tháng"], articles: [31], exactArticles: true}],
  },
  {
    name: "Tra bảng tuổi nghỉ hưu sớm theo năm và giới tính",
    turns: [{question: "Lao động nữ nghỉ ở tuổi thấp hơn tuổi nghỉ hưu bình thường trong năm 2029 thì tuổi thấp nhất là bao nhiêu?",
      phrases: ["53 tuổi", "48 tuổi", "khai thác than trong hầm lò"], articles: [4, 5, 64, 65], exactArticles: true}],
  },
  {
    name: "Thời gian đã làm để tính phép và thời hạn hợp đồng để báo trước",
    turns: [{question: "Tôi ký hợp đồng 24 tháng, làm văn phòng trong điều kiện bình thường, đến nay đã làm tròn một năm. Tôi được nghỉ phép năm mấy ngày? Nếu tôi muốn nghỉ việc để sang công ty khác thì tôi phải báo trước bao lâu?",
      phrases: ["12 ngày làm việc hưởng nguyên lương", "báo trước ít nhất 30 ngày"], articles: [113, 114, 35, 7], exactArticles: true,
      headings: ["1. Số ngày nghỉ phép năm", "2. Thời hạn báo trước khi chấm dứt hợp đồng"]}],
  },
  {
    name: "Ngày nghỉ hưu khi làm tiếp sau khi đã đủ tuổi",
    turns: [{question: "Người lao động đủ tuổi nghỉ hưu nhưng vẫn làm việc theo thỏa thuận với doanh nghiệp thì thời điểm nghỉ hưu được xác định vào ngày nào?",
      phrases: ["vào thời điểm chấm dứt hợp đồng lao động"], forbidden: ["ngày cuối cùng của tháng", "nhiều lần"], articles: [3], exactArticles: true}],
  },
  {
    name: "Thời gian hỗ trợ đóng BHXH tự nguyện",
    turns: [{question: "Nhà nước hỗ trợ tiền đóng BHXH tự nguyện suốt thời gian tham gia hay có giới hạn? Thời gian hỗ trợ tối đa bao lâu?",
      phrases: ["10 năm (120 tháng)", "thời gian bạn tham gia"], forbidden: ["50%"], articles: [5], exactArticles: true}],
  },
  {
    name: "Tập nghề năm 2025 và học phí",
    turns: [{question: "Tháng 10/2025, người sử dụng lao động tuyển người vào học nghề, tập nghề để làm việc cho mình thì thời hạn tập nghề tối đa là bao lâu và có được thu học phí không?",
      phrases: ["3 tháng", "không được thu học phí"], articles: [61], exactArticles: true}],
  },
  {
    name: "Đủ tuổi nghỉ hưu và thiếu thời gian đóng BHXH",
    turns: [{question: "Người tham gia BHXH tự nguyện đã đủ tuổi nghỉ hưu nhưng còn thiếu 4 năm đóng để đủ 15 năm thì có được đóng một lần cho toàn bộ thời gian còn thiếu không?",
      phrases: ["được đóng một lần cho 4 năm", "60 tháng", "15 năm"], forbidden: ["hợp đồng lao động", "đóng bắt buộc"], articles: [7], exactArticles: true}],
  },
  {
    name: "Thiếu quá giới hạn đóng bù dù đã đủ tuổi",
    turns: [{question: "Tôi đã đủ tuổi nghỉ hưu nhưng còn thiếu 61 tháng BHXH tự nguyện. Tôi có được đóng bù một lần cho đủ 15 năm không?",
      phrases: ["chưa thể đóng một lần cho toàn bộ 61 tháng", "60 tháng"], forbidden: ["hợp đồng lao động"], articles: [7], exactArticles: true}],
  },
  {
    name: "Giới hạn đóng trước BHXH tự nguyện",
    turns: [{question: "Một người muốn đóng BHXH tự nguyện trước cho nhiều năm để không phải đóng từng tháng thì được đóng trước tối đa bao nhiêu năm trong một lần?",
      phrases: ["5 năm (60 tháng)"], forbidden: ["một người muốn", "15 năm"], articles: [6], exactArticles: true}],
  },
  {
    name: "Đổi mức đóng trong kỳ đã chọn",
    turns: [{question: "Tôi đóng BHXH tự nguyện 6 tháng một lần. Tôi có thể đổi mức thu nhập và phương thức đóng ngay giữa kỳ được không?",
      phrases: ["sau khi hoàn thành kỳ đó", "nộp tờ khai"], forbidden: ["có thể điều chỉnh ngay"], articles: [4], exactArticles: true}],
  },
  {
    name: "Điều kiện BHXH tự nguyện của người làm tự do",
    turns: [{question: "Một công dân Việt Nam đủ 15 tuổi làm nghề tự do có thể đăng ký tham gia BHXH tự nguyện không?",
      phrases: ["15 tuổi", "bắt buộc", "lương hưu", "trợ cấp hằng tháng"], articles: [2], exactArticles: true}],
  },
  {
    name: "Kỳ đóng BHXH tự nguyện và điều kiện đóng bù",
    turns: [{question: "Đối với BHXH tự nguyện, ngoài đóng hằng tháng tôi có thể chọn những phương thức đóng nào?",
      phrases: ["3, 6 hoặc 12 tháng", "5 năm (60 tháng)", "đủ tuổi nghỉ hưu", "đủ 15 năm"], articles: [36, 6, 7], exactArticles: true}],
  },
  {
    name: "Điều kiện không đạt thuộc về chế độ khác",
    turns: [{question: "Người tham gia BHXH bắt buộc qua đời, gia đình không đủ điều kiện hưởng tuất hằng tháng. Thân nhân có được xem xét trợ cấp tuất một lần không? Những trường hợp nào còn được hưởng tuất một lần?",
      phrases: ["được xét hưởng tiền tuất một lần", "15 năm", "có nguyện vọng", "thừa kế"], articles: [88, 86], exactArticles: true}],
  },
  {
    name: "Số tiền tuất của người đang đóng hoặc bảo lưu",
    turns: [{question: "Người đang tham gia BHXH bắt buộc hoặc đang bảo lưu thời gian đóng qua đời. Mức trợ cấp tuất một lần cho gia đình tính thế nào? Có mức tối thiểu không?",
      phrases: ["1,5 tháng", "2 tháng", "3 tháng", "tháng lẻ"], articles: [89, 88], exactArticles: true, forbidden: ["48 tháng"]}],
  },
  {
    name: "Tháng bắt đầu nhận trợ cấp của thân nhân",
    turns: [{question: "Thân nhân đã đủ điều kiện hưởng trợ cấp tuất hằng tháng. Trợ cấp tính từ tháng người lao động qua đời hay từ tháng sau?",
      phrases: ["liền kề", "sinh"], articles: [87], exactArticles: true, forbidden: ["15 năm"]}],
  },
  {
    name: "Thân nhân đang nhận hai chế độ",
    turns: [{question: "Thân nhân đang hưởng lương hưu có tiếp tục được nhận trợ cấp tuất hằng tháng không?",
      phrases: ["các điểm b, c, d và đ", "tại tháng người lao động chết", "không xét lại", "bằng hoặc cao hơn mức tham chiếu"],
      articles: [86, 18], exactArticles: true}],
  },
  {
    name: "Quyền của thân nhân khi người lao động chưa nghỉ hưu",
    turns: [{question: "Người tham gia BHXH bắt buộc đã có 17 năm đóng BHXH và chưa nghỉ hưu thì qua đời. Thân nhân có được hưởng tiền tuất hằng tháng không?",
      phrases: ["17 năm", "15 năm", "thân nhân", "61%"], articles: [86], exactArticles: true,
      forbidden: ["đủ tuổi nghỉ hưu", "Điều 64"]}],
  },
  {
    name: "Cùng một quyền với hai nguyên nhân tử vong",
    turns: [{question: "Người đóng BHXH bắt buộc mới đóng được 7 tháng rồi qua đời. Người lo mai táng có được nhận trợ cấp mai táng không? Nếu người đó chết do tai nạn lao động thì điều kiện có thay đổi không?",
      phrases: ["7 tháng", "12 tháng", "ngay cả khi", "người lo mai táng"], articles: [85], exactArticles: true,
      forbidden: ["chi phí y tế", "Điều 38"]}],
  },
  {
    name: "Cách tính thời gian liên tục theo điều khoản hướng dẫn",
    turns: [{question: "Thời gian 12 tháng không thuộc đối tượng tham gia BHXH bắt buộc để xét hưởng BHXH một lần được tính từ khi nghỉ hay tính đến tháng nộp hồ sơ?",
      phrases: ["liên tục", "liền kề trước tháng", "không bao gồm"], articles: [14], exactArticles: true,
      forbidden: ["nghỉ việc bất kỳ", "không nhất thiết phải"]}],
  },
  {
    name: "Ngày tháng đóng trong điều kiện chuyển tiếp",
    turns: [{question: "Người có thời gian đóng BHXH trước ngày 01/07/2025 đã dừng tham gia. Trường hợp nào họ có thể hưởng BHXH một lần theo quy định chuyển tiếp?",
      phrases: ["đồng thời", "01/07/2025", "12 tháng", "chưa đủ 20 năm", "đề nghị"], articles: [70, 140],
      forbidden: ["chỉ cần nghỉ việc", "một trong hai điều kiện"]}],
  },
  {
    name: "Tháng bắt đầu hưởng lương hưu với năm sinh đã biết",
    turns: [
      {question: "Lao động nam sinh năm 1965 làm việc trong điều kiện bình thường, khi nào bắt đầu nhận lương hưu?",
        phrases: ["tháng sinh"], articles: [4], forbidden: ["mức bình quân tiền lương", "cho biết giới tính"]},
      {question: "Tháng 7.", phrases: ["4/2027", "5/2027"], articles: [4, 69], forbidden: ["bạn cho biết tháng sinh"]},
    ],
  },
  {
    name: "Tuổi nghỉ hưu là dữ kiện khi hỏi về BHXH một lần",
    turns: [{question: "Người lao động đã đủ tuổi nghỉ hưu nhưng mới có 13 năm đóng BHXH bắt buộc thì có thể đề nghị hưởng BHXH một lần không?",
      phrases: ["13 năm", "15 năm", "có thể đề nghị", "chấm dứt tham gia"], articles: [70], exactArticles: true,
      forbidden: ["không thể đề nghị", "Điều 169"]}],
  },
  {
    name: "Trợ cấp khi đóng vượt và công thức riêng cho từng loại BHXH",
    turns: [{question: "Lao động nữ có 33 năm đóng BHXH tự nguyện, khi nghỉ hưu có được trợ cấp một lần ngoài lương hưu không?",
      phrases: ["33 năm", "3 năm", "0,5 lần", "2 lần", "mức bình quân thu nhập"], articles: [100], exactArticles: true,
      forbidden: ["mức bình quân tiền lương", "bạn cho biết"]}],
  },
  {
    name: "Điều chỉnh khoản lương hưu đang hưởng",
    turns: [{question: "Lương hưu tôi đang nhận có được điều chỉnh theo thời gian hay cứ giữ nguyên?",
      phrases: ["chỉ số giá tiêu dùng", "Chính phủ"], articles: [67], exactArticles: true,
      forbidden: ["giới tính", "tổng số năm đã đóng"]}],
  },
  {
    name: "Danh sách hình thức kỷ luật theo đúng điều",
    turns: [{question: "Các hình thức xử lý kỷ luật lao động gồm những gì?",
      phrases: ["Khiển trách", "Kéo dài thời hạn nâng lương", "Cách chức", "Sa thải"],
      articles: [124], exactArticles: true, forbidden: ["phạt tiền từ"]}],
  },
  {
    name: "Khoản trợ cấp tính riêng cho mỗi con",
    turns: [{question: "Nếu nhận nuôi con nuôi dưới 6 tháng tuổi, mức trợ cấp một lần được tính theo mức nào?",
      phrases: ["mỗi con", "2 lần mức tham chiếu", "tháng nhận nuôi"], articles: [58], exactArticles: true}],
  },
  {
    name: "Chủ hộ kinh doanh hỏi thời điểm tham gia BHXH",
    turns: [{
      question: "Chủ hộ kinh doanh có đăng ký kinh doanh và nộp thuế theo phương pháp kê khai có thuộc đối tượng tham gia BHXH bắt buộc không? Nếu có thì áp dụng từ thời điểm nào?",
      phrases: ["01/07/2025", "01/01/2026", "trên 1 tỷ đồng", "từ 1 tỷ đồng trở xuống", "01/07/2029"],
      articles: [2, 3, 44], exactArticles: true,
    }],
  },
  {
    name: "Hai hợp đồng và việc đóng BHXH khi tạm hoãn",
    turns: [{
      question: "Một người đồng thời ký hợp đồng lao động với hai doanh nghiệp thì tham gia BHXH bắt buộc theo hợp đồng nào? Nếu hợp đồng đang dùng làm căn cứ đóng bị tạm hoãn thì xử lý ra sao?",
      phrases: ["giao kết đầu tiên", "thỏa thuận", "thứ tự thời gian có hiệu lực"], articles: [2], exactArticles: true,
      forbidden: ["Điều 13", "Điều 30"],
    }],
  },
  {
    name: "BHXH của người lao động Việt Nam có hợp đồng ngắn hạn",
    turns: [{
      question: "Hợp đồng lao động xác định thời hạn 2 tháng có thuộc diện tham gia bảo hiểm xã hội bắt buộc không, hay chỉ hợp đồng từ 3 tháng trở lên mới phải đóng?",
      phrases: ["2 tháng đã đủ", "từ đủ 1 tháng", "công dân Việt Nam", "điểm a khoản 1 Điều 2"],
      articles: [2], exactArticles: true, forbidden: ["Chỉ hợp đồng từ 3 tháng"],
    }],
  },
  {
    name: "BHXH của người lao động nước ngoài dưới ngưỡng 12 tháng",
    turns: [{
      question: "Người lao động nước ngoài ký HĐLĐ 11 tháng tại Việt Nam có phải đóng BHXH bắt buộc không?",
      phrases: ["11 tháng chưa đạt", "từ đủ 12 tháng", "nội bộ doanh nghiệp", "điều ước quốc tế"],
      articles: [2], exactArticles: true, forbidden: ["từ đủ 1 tháng"],
    }],
  },
  {
    name: "Thời hạn báo trước theo hợp đồng 24 tháng",
    turns: [{
      question: "Chị Hương có HĐLĐ xác định thời hạn 24 tháng muốn nghỉ theo quyền thông thường phải báo trước ít nhất bao lâu?",
      phrases: ["30 ngày", "điểm b khoản 1 Điều 35"], articles: [35], exactArticles: true,
      citationLabels: ["Điều 35 · Khoản 1 · Điểm b"],
      forbidden: ["45 ngày", "03 ngày làm việc"],
    }],
  },
  {
    name: "Số ngày điều chuyển vượt giới hạn",
    turns: [{
      question: "Công ty Minh Long muốn tạm chuyển người lao động sang công việc khác tổng cộng 75 ngày làm việc trong năm thì cần điều kiện gì đối với phần vượt 60 ngày?",
      phrases: ["15 ngày", "đồng ý bằng văn bản", "60 ngày làm việc"], articles: [29], exactArticles: true,
      forbidden: ["tiền lương ngừng việc"],
    }],
  },
  {
    name: "Mức lương trong tình huống thử việc có lời dẫn",
    turns: [{
      question: "Hai bên cần xác định quyền, nghĩa vụ của mỗi bên. Mức lương của vị trí chính thức là 12 triệu đồng/tháng; mức lương thử việc thấp nhất theo luật là bao nhiêu?",
      phrases: ["10.200.000 đồng/tháng", "85%"], articles: [26], exactArticles: true,
      forbidden: ["180 ngày"],
    }],
  },
  {
    name: "Người đang hưởng lương hưu hỏi nghĩa vụ đóng BHXH",
    turns: [{
      question: "Tôi đang nhận lương hưu, ký hợp đồng mới thì có phải đóng BHXH bắt buộc không?",
      phrases: ["không phải đóng BHXH bắt buộc", "điểm a khoản 7 Điều 2", "cả ba loại bảo hiểm"],
      articles: [2, 168], exactArticles: true, forbidden: ["nhiều lần hợp đồng"],
    }],
  },
  {
    name: "Kết hôn là dữ kiện xét giấy phép lao động",
    turns: [{
      question: "Công dân nước ngoài kết hôn với người Việt Nam và sinh sống trên lãnh thổ Việt Nam có phải xin giấy phép lao động không?",
      phrases: ["không phải xin giấy phép lao động", "khoản 8 Điều 154", "3 ngày làm việc"], articles: [154, 9],
      exactArticles: true, forbidden: ["nghỉ hưởng nguyên lương", "Điều 115"],
    }],
  },
  {
    name: "Chi phí ăn ở của người giúp việc",
    turns: [{
      question: "Chủ nhà có được tự ý trừ lương người giúp việc gia đình để thu tiền ăn ở không?",
      phrases: ["không được tự đặt", "50%", "tối thiểu vùng"], articles: [89], exactArticles: true,
      forbidden: ["Điều 102"],
    }],
  },
  {
    name: "Hỏi quyền giữ căn cước của người giúp việc",
    turns: [{
      question: "Chủ nhà có được quyền giữ giấy tờ tùy thân của người giúp việc gia đình làm tin không?",
      phrases: ["không được giữ", "khoản 3 Điều 165"], articles: [165], exactArticles: true,
      forbidden: ["tiền phạt", "triệu đồng", "đặt cọc"],
    }],
  },
  {
    name: "Cùng địa điểm làm việc, thay đổi tuổi người lao động",
    turns: [{
      question: "Em 14 tuổi, công ty có được thuê em làm việc ở nhà nghỉ không?",
      phrases: ["công việc nhẹ", "điểm b khoản 5 Điều 3"], articles: [143, 147, 3], exactArticles: true,
    }],
  },
  {
    name: "Căn cứ cấm địa điểm đối với người lao động 16 tuổi",
    turns: [{
      question: "Em 16 tuổi, công ty có được thuê em làm việc ở nhà nghỉ không?",
      phrases: ["không được", "nhà nghỉ", "điểm d khoản 2 Điều 147"], articles: [147], exactArticles: true,
    }],
  },
  {
    name: "Giờ học và lịch làm việc của người chưa đủ 15 tuổi",
    turns: [{
      question: "Em 14 tuổi, công ty có được xếp ca làm trùng lịch học không?",
      phrases: ["giờ học", "điểm b khoản 1 Điều 145"], articles: [145], exactArticles: true,
      forbidden: ["làm việc ban đêm", "20 giờ mỗi tuần"],
    }],
  },
  {
    name: "Người lao động chủ động nghỉ theo xác nhận y tế",
    turns: [{
      question: "Lao động nữ mang thai có xác nhận việc tiếp tục làm việc ảnh hưởng xấu tới thai nhi thì có quyền đơn phương chấm dứt hợp đồng không?",
      phrases: ["có quyền đơn phương chấm dứt", "thông báo cho công ty", "gửi kèm xác nhận"],
      articles: [35, 138], exactArticles: true, forbidden: ["điều 37", "điều 125"],
    }],
  },
  {
    name: "Công việc và lương sau khi nghỉ hết thai sản",
    turns: [{
      question: "Người lao động có được bảo đảm nhận lại công việc cũ sau khi hết thời gian nghỉ thai sản không và mức lương được giải quyết như thế nào?",
      phrases: ["việc làm cũ", "bố trí việc làm khác", "không thấp hơn"], articles: [140], exactArticles: true,
      forbidden: ["người cha", "đủ 04 tháng"],
    }],
  },
  {
    name: "Hợp đồng vượt giới hạn thời hạn",
    turns: [{
      question: "Cửa hàng muốn ký với tôi hợp đồng có ngày hết hạn sau 40 tháng kể từ ngày có hiệu lực. Loại hợp đồng có thời hạn được ký dài tới mức đó không?",
      phrases: ["40 tháng vượt giới hạn", "36 tháng"], articles: [20], exactArticles: true,
    }],
  },
  {
    name: "So sánh lương thử việc với mức đề xuất",
    turns: [{
      question: "Tôi nhận việc khi mức lương của vị trí này là 12 triệu đồng mỗi tháng. Chỉ xét mức sàn tiền lương thử việc, hai bên có thể chốt 9 triệu một tháng không?",
      phrases: ["thấp hơn sàn", "10.200.000", "85%"], articles: [26], exactArticles: true,
    }],
  },

  {
    name: "Hai người hỏi về hai nguồn chi trả",
    turns: [{
      question: "Ngày phép năm của tôi thì công ty trả lương hay quỹ BHXH chi? Chị tôi chỉ đóng BHXH tự nguyện thì có được hưởng chế độ ốm đau khi phải nghỉ ở nhà không?",
      phrases: ["Công ty trả nguyên lương", "không được hưởng chế độ ốm đau"],
      articles: [113, 94, 67, 4], exactArticles: true, forbidden: ["trước ngày 01 tháng 01 năm 1995"],
    }],
  },
  {
    name: "Nghỉ chuyển ca qua đêm",
    turns: [{
      question: "Hôm qua tôi tan ca lúc 22 giờ, sáng nay 7 giờ phải vào làm ca mới. Tôi đổi từ ca tối sang ca sáng như vậy thì còn thiếu mấy tiếng nghỉ?",
      phrases: ["9 giờ", "thiếu 3 giờ"], articles: [110], exactArticles: true,
    }],
  },
  {
    name: "Người hưởng lương hưu ký hợp đồng mới",
    turns: [{
      question: "Tôi đã đến tuổi nghỉ hưu và đang nhận lương hưu hằng tháng. Một công ty mời tôi ký hợp đồng lao động mới. Nếu đi làm lại tôi có được nhận cả lương hưu và tiền lương theo hợp đồng không?",
      phrases: ["hưởng quyền lợi hưu trí", "tiền lương"], articles: [149], exactArticles: true,
    }],
  },

  {
    name: "Nút Bảo hiểm & Nghỉ phép",
    turns: [{...leaveAndInsurance, card: true}],
  },
  {
    name: "Gõ câu hỏi về phép năm và BHXH",
    turns: [leaveAndInsurance],
  },
  {
    name: "Hỏi ngày phép và số chế độ bảo hiểm bằng lời nói thường ngày",
    turns: [{...leaveAndInsurance, question: "Cty cho nghỉ phép năm có mấy ngày á? BHXH gồm mấy chế độ vậy?",
      phrases: [...leaveAndInsurance.phrases, "5 chế độ", "4 chế độ"],
      forbidden: [...leaveAndInsurance.forbidden, "ba chế độ chính", "không có quy định cụ thể"]}],
  },
  {
    name: "Gõ tắt hai ý về phép và bảo hiểm trên điện thoại",
    turns: [{...leaveAndInsurance, question: "nghi phep nam bn ngay + bhxh co nhung che do nao",
      forbidden: [...leaveAndInsurance.forbidden, "trợ cấp hưu trí xã hội"]}],
  },
  {
    name: "Công nhân hỏi số ngày phép và quyền lợi bảo hiểm",
    turns: [{...leaveAndInsurance, question: "Theo luật thì công nhân một năm nghỉ được mấy ngày phép, bảo hiểm xã hội thì được hưởng những chế độ nào ạ?",
      forbidden: [...leaveAndInsurance.forbidden, "30 ngày phép", "dưới 15 năm"]}],
  },
  {
    name: "Năm sinh khác với thời gian công tác tính BHXH",
    turns: [{...leaveAndInsurance, question: "Tôi sinh năm 1993. Quy định về số ngày nghỉ phép năm và chế độ bảo hiểm xã hội?"}],
  },
  {
    name: "Ngày sinh có dấu chấm trước câu hỏi phép và BHXH",
    turns: [{...leaveAndInsurance, question: "Tôi sinh ngày 01.04.1993. Quy định về số ngày nghỉ phép năm và chế độ bảo hiểm xã hội?"}],
  },
  {
    name: "Hỏi phép hiện nay sau khi nêu công tác trước 1995",
    turns: [{question: "Tôi có giai đoạn công tác trước năm 1995. Hiện tôi muốn biết mỗi năm được nghỉ phép bao nhiêu ngày?",
      phrases: ["12 ngày làm việc", "14 ngày làm việc", "16 ngày làm việc", "5 năm"], articles: [113, 114, 66], exactArticles: true,
      forbidden: ["Điều 13 ", "1995", "thời gian đã đóng bảo hiểm"]}],
  },
  {
    name: "Số ngày phép của người chưa thành niên",
    turns: [{question: "Em sinh năm 2010. Em đã làm đủ 12 tháng trong điều kiện bình thường. Em được nghỉ phép năm bao nhiêu ngày?",
      phrases: ["14 ngày làm việc hưởng nguyên lương", "chưa đủ 18 tuổi"], articles: [113, 114, 143], exactArticles: true,
      forbidden: ["Hợp đồng lao động là", "1995"]}],
  },
  {
    name: "Bên trả lương trong ngày phép năm",
    turns: [{question: "Ngày nghỉ phép năm của tôi là do công ty hay BHXH trả tiền?",
      phrases: ["Công ty trả nguyên lương", "tại thời điểm bạn nghỉ"],
      articles: [113, 94, 67], exactArticles: true, forbidden: ["lương hưu", "1995", "Điều 13"]}],
  },
  {
    name: "Khoảng nghỉ của một người giữa hai ca làm việc",
    turns: [{question: "Khi công ty bố trí làm việc theo ca, thời gian nghỉ ngơi ít nhất giữa hai ca làm việc liền kề là bao nhiêu giờ?",
      phrases: ["ít nhất 12 giờ", "chuyển sang ca làm việc khác"], articles: [110], exactArticles: true,
      forbidden: ["48 giờ", "Hợp đồng lao động", "45 phút"]}],
  },
  {
    name: "Tăng ca và số ngày phép năm",
    turns: [{question: "Nếu tôi tăng ca 8 giờ thì có được thêm một ngày phép năm không?",
      phrases: ["không tự làm tăng số ngày phép", "số tháng làm việc thực tế"],
      articles: [113, 114, 66], exactArticles: true, forbidden: ["Hợp đồng lao động là", "150%", "1995"]}],
  },
  {
    name: "Tạm ứng tiền lương khi nghỉ phép trước kỳ lương",
    turns: [{question: "Tôi nghỉ phép năm 4 ngày nhưng chưa tới kỳ trả lương. Tôi có được tạm ứng lương không?",
      phrases: ["có quyền được tạm ứng lương", "tiền lương của 4 ngày đó"], articles: [113, 101], exactArticles: true,
      forbidden: ["12 ngày làm việc", "Hợp đồng lao động là", "1995"]}],
  },
  {
    name: "Tiền thanh toán phép còn lại lúc thôi việc",
    turns: [{question: "Khi thôi việc tôi còn 4 ngày phép. Công ty căn cứ tiền lương của tháng nào để thanh toán?",
      phrases: ["tháng liền trước tháng bạn thôi việc", "số ngày làm việc bình thường", "nhân với số ngày phép"],
      articles: [113, 67, 54], exactArticles: true, forbidden: ["12 ngày làm việc", "Hợp đồng lao động là", "1995"]}],
  },
  {
    name: "Còn làm việc và muốn đổi phép thành tiền",
    turns: [{question: "Tôi vẫn đang làm ở công ty, chưa nghỉ việc và còn 4 ngày phép năm. Công ty có bắt buộc đổi ra tiền cho tôi không?",
      phrases: ["không bắt buộc phải đổi", "3 năm một lần"], articles: [113], exactArticles: true,
      forbidden: ["12 ngày làm việc", "tháng liền trước", "Hợp đồng lao động là"]}],
  },
  {
    name: "Quyền lợi khi còn ngày phép lúc mất việc",
    turns: [{question: "Người lao động bị mất việc làm, thôi việc mà chưa nghỉ hằng năm hoặc chưa nghỉ hết số ngày nghỉ hằng năm thì được giải quyết như thế nào?",
      phrases: ["phải trả tiền lương cho những ngày phép năm", "khoản 3 Điều 113"],
      articles: [113], exactArticles: true, forbidden: ["loại hợp đồng", "Điều 13", "Hợp đồng lao động là"]}],
  },
  {
    name: "Nghỉ ốm trùng với ngày phép",
    turns: [{question: "Tôi bị ốm trong hai ngày đã đăng ký nghỉ phép năm hưởng nguyên lương. Hai ngày này tôi còn được hưởng chế độ ốm đau từ BHXH không?",
      phrases: ["không được hưởng thêm chế độ ốm đau", "Công ty trả nguyên lương", "khoản 2 Điều 42"],
      articles: [42, 113, 94, 67], exactArticles: true, forbidden: ["lương hưu", "1995", "Điều 13"]}],
  },
  {
    name: "Số dư phép năm có kỳ nghỉ ốm riêng",
    turns: [{question: "Bảng phép năm nay của tôi ghi tổng cộng 13 ngày phép. Tôi đã dùng 4 ngày phép năm. Tháng trước tôi nghỉ ốm 3 ngày riêng, đã hưởng chế độ ốm đau của BHXH. Tôi còn bao nhiêu ngày phép?",
      phrases: ["9 ngày phép", "4 ngày trong tổng số 13 ngày", "được tính riêng"], articles: [113, 42],
      exactArticles: true, forbidden: ["75%", "lương hưu", "1995", "Điều 13"]}],
  },
  {
    name: "Ngày phép thường niên và quyền lợi BHXH",
    turns: [{...leaveAndInsurance,
      question: "Cho hỏi tôi có bao nhiêu ngày phép thường niên và quyền lợi BHXH gồm những gì?",
    }],
  },
  {
    name: "Đã đủ điều kiện lương hưu nhưng hỏi về trợ cấp thôi việc",
    turns: [{
      question: "Em đã đủ điều kiện hưởng lương hưu khi nghỉ việc. Em có được hưởng trợ cấp thôi việc không?",
      phrases: ["Không.", "Điều 46", "không được hưởng trợ cấp thôi việc"],
      articles: [46], exactArticles: true, forbidden: ["giới tính", "tỷ lệ hưởng", "Hợp đồng lao động là"],
    }],
  },
  {
    name: "Ngày phép có lương và các chế độ khi đóng bảo hiểm",
    turns: [{...leaveAndInsurance,
      question: "Trong năm người lao động được nghỉ mấy ngày phép có lương? Đóng bảo hiểm xã hội được hưởng những chế độ nào?",
    }],
  },
  {
    name: "Lời dẫn trước hai câu hỏi quyền lợi",
    turns: [{...leaveAndInsurance,
      question: "Tôi có 2 câu hỏi. Phép năm được mấy ngày? BHXH gồm những chế độ nào?",
    }],
  },
  {
    name: "Căn cứ chấm dứt khi điều trị với hợp đồng ngắn hạn",
    turns: [{
      question: "Với HĐLĐ dưới 12 tháng, căn cứ đơn phương do ốm đau được xác định theo tỷ lệ nào của thời hạn hợp đồng?",
      phrases: ["quá một nửa thời hạn hợp đồng", "khả năng lao động vẫn chưa hồi phục"],
      articles: [36], exactArticles: true, forbidden: ["Điều 37", "Điều 35", "Hợp đồng lao động là"],
    }],
  },
  {
    name: "Hỏi BHXH trước, phép năm sau",
    turns: [{...leaveAndInsurance,
      question: "Xin hỏi chế độ BHXH & số ngày nghỉ hằng năm?",
      headings: ["1. Các chế độ bảo hiểm xã hội", "2. Số ngày nghỉ phép năm"],
    }],
  },
  {
    name: "Hỏi tự nhiên về ngày phép và quyền lợi khi đóng BHXH",
    turns: [{...leaveAndInsurance,
      question: "Mỗi năm tôi được nghỉ phép bao nhiêu ngày và nếu đóng BHXH thì được hưởng những quyền lợi nào?",
    }],
  },
  {
    name: "Chỉ hỏi số ngày phép mỗi năm",
    turns: [{question: "Mỗi năm tôi được mấy ngày phép?",
      phrases: ["12 ngày làm việc", "14 ngày làm việc", "16 ngày làm việc", "5 năm", "tỷ lệ"],
      articles: [113, 114], forbidden: ["Hợp đồng lao động là", "Điều 13", "1995", "các chế độ bảo hiểm xã hội"],
    }],
  },
  {
    name: "Hợp đồng chỉ là dữ kiện nền",
    turns: [{...leaveAndInsurance,
      question: "Tôi có hợp đồng lao động. Trong một năm tôi được bao nhiêu ngày nghỉ phép, và bảo hiểm xã hội có những chế độ gì?",
    }],
  },
  {
    name: "Thời hạn hợp đồng là dữ kiện nền cho phép năm và BHXH",
    turns: [{...leaveAndInsurance,
      question: "Tôi ký hợp đồng 12 tháng. Tôi được mấy ngày nghỉ phép trong năm và tham gia BHXH thì được hưởng quyền lợi gì?",
    }],
  },
  {
    name: "Hợp đồng ghi ít ngày phép hơn luật",
    turns: [{
      question: "Tôi làm công việc văn phòng trong điều kiện bình thường. Tôi đã làm đủ 12 tháng, chưa dùng ngày phép nào. Hợp đồng của tôi ghi mỗi năm chỉ cho nghỉ 6 ngày phép. Tôi được nghỉ bao nhiêu ngày?",
      phrases: ["12 ngày làm việc", "6 ngày phép mỗi năm", "thấp hơn mức luật định"],
      articles: [113, 114, 15], exactArticles: true, forbidden: ["Điều 13", "Hợp đồng lao động là"],
    }],
  },
  {
    name: "Phân biệt thời hạn hợp đồng và số tháng đã làm",
    turns: [{
      question: "Hợp đồng của tôi có thời hạn 12 tháng. Tôi chưa làm đủ 12 tháng, mới làm 6 tháng trong điều kiện bình thường. Tôi được nghỉ phép năm bao nhiêu ngày?",
      phrases: ["6 ngày làm việc", "12 × 6 / 12"], articles: [113, 66], exactArticles: true,
      forbidden: ["Điều 13", "Hợp đồng lao động là", "Bạn đã làm đủ 12 tháng"],
    }],
  },
  {
    name: "Nhân viên hỏi hai câu riêng về phép năm và BHXH",
    turns: [{...leaveAndInsurance,
      question: "Cho mình hỏi một năm nhân viên được nghỉ phép bao nhiêu ngày? Còn BHXH có những chế độ gì?",
    }],
  },
  {
    name: "Phép năm theo công việc thực tế và các chế độ BHXH",
    turns: [{
      question: "Tôi đã làm đủ 12 tháng trong điều kiện bình thường. Tôi được nghỉ phép năm bao nhiêu ngày và BHXH có những chế độ gì?",
      phrases: ["12 ngày làm việc hưởng nguyên lương", "BHXH bắt buộc", "ốm đau", "BHXH tự nguyện"],
      headings: leaveAndInsurance.headings, articles: [113, 114, 4], exactArticles: true,
      forbidden: ["Điều 13", "1995", "Công việc và đối tượng của bạn thuộc nhóm nào"],
    }],
  },
  {
    name: "Đổi chủ đề từ hợp đồng sang phép và BHXH",
    turns: [
      {question: "Hợp đồng lao động có những loại nào?", phrases: ["hai loại", "36 tháng"], articles: [20]},
      leaveAndInsurance,
    ],
  },
  {
    name: "Ngày phép trong năm và quyền lợi từ BHXH",
    turns: [{...leaveAndInsurance,
      question: "Mình có bao nhiêu ngày phép trong năm và được hưởng quyền lợi gì từ BHXH?",
    }],
  },
  {
    name: "Phép công ty cho nghỉ và chế độ BHXH",
    turns: [{...leaveAndInsurance,
      question: "Công ty cho nghỉ phép năm bao nhiêu ngày và chế độ BHXH gồm những gì?",
    }],
  },
  {
    name: "Hỏi hai ý bằng từ với",
    turns: [{...leaveAndInsurance,
      question: "Tôi được nghỉ mấy ngày phép một năm với BHXH có những chế độ nào?",
    }],
  },
  {
    name: "Đổi từ báo trước khi nghỉ việc sang ngày nghỉ",
    turns: [
      {question: "Thời hạn báo trước khi nghỉ việc là bao lâu?", phrases: ["45 ngày", "30 ngày"], articles: [35]},
      {question: "Nghỉ bao nhiêu ngày vậy?", phrases: ["Bạn đang hỏi", "12 ngày làm việc", "24 giờ liên tục"],
        articles: [111, 113], exactArticles: true, forbidden: ["Điều 13", "1995", "45 ngày"]},
    ],
  },
  {
    name: "Làm rõ loại ngày nghỉ",
    turns: [
      {question: "Hợp đồng lao động có những loại nào?", phrases: ["hai loại", "36 tháng"], articles: [20]},
      {question: "Người lao động được mấy ngày nghỉ?", phrases: ["12 ngày làm việc", "24 giờ liên tục", "Bạn đang hỏi"],
        articles: [111, 113], forbidden: ["hợp đồng lao động là", "1995"]},
      {question: "Phép năm", phrases: ["12 ngày làm việc", "14 ngày làm việc", "16 ngày làm việc", "5 năm"],
        articles: [113, 114], forbidden: ["ngày nghỉ hằng tuần", "1995"]},
    ],
  },
  {
    name: "Công ty muốn chấm dứt trong khi người lao động đang nghỉ phép",
    turns: [{
      question: "Tôi đang nghỉ phép năm. Trong thời gian này công ty có được đơn phương chấm dứt hợp đồng không?",
      phrases: ["không được đơn phương chấm dứt", "Khoản 2 Điều 37"],
      articles: [37], exactArticles: true, forbidden: ["12 ngày làm việc", "Hợp đồng lao động là", "1995"],
    }],
  },
  {
    name: "Hỏi tiếp ngày nghỉ khi con kết hôn",
    turns: [
      {question: "Con tôi sắp kết hôn. Tôi được nghỉ mấy ngày hưởng lương?",
        phrases: ["01 ngày hưởng nguyên lương", "thông báo"], articles: [115], exactArticles: true},
      {question: "Nghỉ bao nhiêu ngày vậy?", phrases: ["01 ngày hưởng nguyên lương", "thông báo"],
        articles: [115], exactArticles: true, forbidden: ["12 ngày làm việc", "Điều 13"]},
    ],
  },
  {
    name: "Hai khoảng nghỉ",
    turns: [
      {
        question: "Tôi làm ca từ 21 giờ đến 5 giờ sáng và chỉ được nghỉ giữa ca 17 phút. Giữa hai ca tôi được nghỉ 9 giờ. Mỗi khoảng còn thiếu bao nhiêu?",
        phrases: ["45 phút", "28 phút", "12 giờ", "3 giờ"],
        articles: [109, 110],
      },
    ],
  },
  {
    name: "Cập nhật phép",
    turns: [
      {
        question: "Công ty cấp cho tôi 18 ngày phép năm, tôi đã nghỉ 3,5 ngày. Tôi còn lại mấy ngày phép?",
        phrases: ["14,5"],
        articles: [113],
      },
      {
        question: "Tôi đính chính, tôi đã dùng 8 ngày trong kỳ đó. Tôi còn bao nhiêu?",
        phrases: ["10 ngày phép"],
        articles: [113],
      },
    ],
  },
  {
    name: "Mốc hưu cá nhân",
    turns: [
      {
        question: "Tôi làm văn phòng trong điều kiện bình thường, tháng nào tôi đủ tuổi nghỉ hưu?",
        phrases: ["tháng và năm sinh", "giới tính"],
        articles: [],
      },
      {
        question: "Tôi là nữ, sinh tháng 06/1970.",
        phrases: ["10/2027", "11/2027"],
        articles: [4],
      },
    ],
  },
  {
    name: "Kỷ luật và ca đêm",
    turns: [
      {
        question: "Em mang thai tháng thứ 7 và đang chăm con 9 tháng tuổi. Em đồng ý làm ca đêm thì xưởng có được xếp ca và xử lý kỷ luật em lúc này không?",
        phrases: ["kể cả khi bạn đồng ý", "không được xử lý kỷ luật"],
        articles: [137, 122],
      },
    ],
  },
  {
    name: "Quốc khánh",
    turns: [
      {
        question: "Dịp Quốc khánh người lao động Việt Nam được nghỉ hưởng lương mấy ngày? Nếu làm thêm ban ngày vào chính ngày lễ thì tiền công tính bao nhiêu phần trăm?",
        phrases: ["2 ngày", "300%"],
        articles: [112, 98],
      },
    ],
  },
  {
    name: "Trợ cấp ốm",
    turns: [
      {
        question: "Em làm công việc bình thường, đã đóng BHXH 30 năm. Nghỉ ốm thông thường thì tối đa bao nhiêu ngày một năm và BHXH trả theo tỷ lệ nào?",
        phrases: ["60 ngày", "75%"],
        articles: [43, 45],
      },
    ],
  },
  {
    name: "Hai công ty",
    turns: [
      {
        question: "Theo Điều 19 Bộ luật Lao động, ký hợp đồng lao động với hai công ty có hợp pháp không và việc tham gia bảo hiểm xã hội, bảo hiểm y tế được xử lý thế nào?",
        phrases: ["từng hợp đồng", "Khoản 2 Điều 19"],
        articles: [19],
      },
    ],
  },
  {
    name: "Phép và tiền",
    turns: [
      {
        question: "Em làm đủ 12 tháng trong điều kiện bình thường, được nghỉ hằng năm bao nhiêu ngày và khi thôi việc công ty phải thanh toán phần phép chưa nghỉ thế nào?",
        phrases: ["12 ngày", "phải thanh toán"],
        articles: [113],
      },
    ],
  },
  {
    name: "Thẻ ra vào",
    turns: [
      {
        question: "Sáng nay thẻ của em bị khóa. Người quản lý khóa thẻ ra vào và nói em tạm đình chỉ. Như vậy có hợp pháp không?",
        phrases: ["chưa đủ", "xác minh", "90 ngày"],
        articles: [128],
      },
    ],
  },
  {
    name: "Thâm niên 19 năm",
    turns: [
      {
        question: "Tôi đã làm cho cùng một công ty 19 năm, ngoài phép năm cơ bản tôi được cộng thêm mấy ngày phép thâm niên?",
        phrases: ["19 năm", "3 ngày phép thâm niên"],
        articles: [114],
      },
    ],
  },
  {
    name: "Người nhận lương",
    turns: [
      {
        question: "Nếu tôi không thể nhận lương trực tiếp thì có được ủy quyền cho người khác nhận thay không?",
        phrases: ["ủy quyền hợp pháp"],
        articles: [94],
      },
    ],
  },
  {
    name: "Người mới đóng BHXH",
    turns: [
      {
        question: "Em đóng BHXH lần đầu từ tháng 10/2025, ngừng đóng đủ 12 tháng thì em có được rút BHXH một lần vì lý do đó không?",
        phrases: ["10/2025", "không được rút", "12 tháng"],
        articles: [70],
      },
    ],
  },
  {
    name: "Thời gian chờ việc",
    turns: [
      {
        question: "Công ty tạm đình chỉ công việc của tôi để xác minh thì thời gian tối đa là bao nhiêu ngày, và có phải tạm ứng tiền lương cho tôi không?",
        phrases: ["15 ngày", "90 ngày", "50%"],
        articles: [128],
      },
    ],
  },
  {
    name: "Công việc và địa bàn",
    turns: [
      {
        question: "Phụ lục III Nghị định 135/2020/NĐ-CP có phải danh mục địa bàn nghỉ hưu sớm còn hiệu lực sau ngày 01/07/2025 không?",
        phrases: ["khai thác than", "bị bãi bỏ", "26/2025/TT-BNV"],
        articles: [44],
      },
    ],
  },
  {
    name: "Đổi việc KCS",
    turns: [
      {
        question: "Chị Hiền ký hợp đồng lao động 36 tháng ở vị trí KCS, nhưng ngay từ đầu công ty bắt chị cắt chỉ thừa suốt 3 tháng. Chị nhiều lần kiến nghị, công ty không giải thích. Nếu chị nghỉ việc không báo trước thì có trái pháp luật không?",
        phrases: ["có cơ sở", "60 ngày làm việc", "bằng văn bản", "30 ngày"],
        articles: [29, 35, 39],
      },
    ],
  },
  {
    name: "Hai loại hợp đồng và thử việc",
    turns: [
      {
        question: "Hợp đồng lao động có những loại nào & thời hạn thử việc tối đa?",
        phrases: ["không xác định thời hạn", "36 tháng", "180 ngày", "60 ngày", "30 ngày", "6 ngày làm việc"],
        articles: [20, 25],
      },
    ],
  },
  {
    name: "Cộng tác viên có lương và chịu giám sát",
    turns: [
      {
        question: "Xưởng ký hợp đồng khoán với em nhưng vẫn trả lương hằng tháng và trực tiếp giám sát công việc của em. Xét về bản chất, đây là hợp đồng gì?",
        phrases: ["đây là hợp đồng lao động", "quản lý"],
        forbidden: ["không được coi là hợp đồng lao động"],
        articles: [13],
      },
    ],
  },
  {
    name: "Bổ sung thời hạn hợp đồng",
    turns: [
      {
        question: "Tôi muốn nộp đơn xin nghỉ việc vào tháng sau. Tôi phải báo trước cho công ty bao nhiêu ngày?",
        phrases: ["45 ngày", "30 ngày", "3 ngày làm việc", "thời hạn bao nhiêu tháng"],
        articles: [35],
      },
      {
        question: "Hợp đồng 24 tháng, công việc văn phòng.",
        phrases: ["ít nhất 30 ngày"],
        articles: [35],
      },
    ],
  },
  {
    name: "Hai khoản tiền khi sinh con",
    turns: [
      {
        question: "Tháng 9/2026 tôi sinh con đầu lòng. Tôi đóng đủ 12 tháng BHXH trước khi sinh, nghỉ thai sản 6 tháng, tiền lương bình quân đóng BHXH của 6 tháng trước khi nghỉ là 7.500.000 đồng/tháng. Tổng tiền chế độ thai sản là bao nhiêu?",
        phrases: ["45.000.000", "5.060.000", "50.060.000"],
        articles: [58, 59],
      },
    ],
  },
  {
    name: "Đã nêu thời hạn hợp đồng",
    turns: [
      {
        question: "Hợp đồng lao động của em có thời hạn 7 tháng. Nếu em muốn nghỉ việc đúng luật thì cần báo trước bao nhiêu ngày làm việc?",
        phrases: ["ít nhất 3 ngày làm việc"],
        forbidden: ["thời hạn bao nhiêu tháng"],
        articles: [35],
      },
    ],
  },
  {
    name: "Giữ bằng tốt nghiệp",
    turns: [
      {
        question: "Tháng 11/2026 công ty đang giữ bản chính bằng tốt nghiệp của tôi để buộc tôi ở lại. Công ty có vi phạm điều cấm của Bộ luật Lao động không và tổ chức bị phạt bao nhiêu?",
        phrases: ["điều 17", "40.000.000", "50.000.000", "trả lại"],
        articles: [17, 15],
        heading: "2. Mức xử phạt vi phạm hành chính:",
        forbidden: ["30/11/2026"],
      },
    ],
  },
  {
    name: "Cha mẹ nghỉ khi con kết hôn",
    turns: [
      {
        question: "Con trai nuôi của tôi sắp đi lấy vợ. Tôi đang làm ở xưởng, được nghỉ hưởng lương mấy ngày để dự đám cưới?",
        phrases: ["01 ngày hưởng nguyên lương", "thông báo"],
        forbidden: ["03 ngày hưởng nguyên lương"],
        articles: [115],
      },
    ],
  },
  {
    name: "Mức lương sau điều chuyển",
    turns: [{question: "Sau thời gian bảo lưu, lương công việc mới phải bằng bao nhiêu phần trăm lương công việc cũ?",
      phrases: ["85%", "không được thấp hơn mức lương tối thiểu", "30 ngày làm việc"], articles: [29], exactArticles: true}],
  },
  {
    name: "Từ chối sửa đổi hợp đồng",
    turns: [{question: "Nếu đề nghị sửa đổi HĐLĐ không được bên kia chấp thuận thì hợp đồng hiện tại xử lý thế nào?",
      phrases: ["tiếp tục thực hiện hợp đồng đã giao kết"], forbidden: ["30 ngày", "không xác định thời hạn"],
      articles: [33], exactArticles: true}],
  },
  {
    name: "Hợp đồng khi bị tạm giam",
    turns: [{question: "Người lao động bị tạm giam theo tố tụng hình sự thì hợp đồng lao động xử lý thế nào?",
      phrases: ["tạm hoãn", "15 ngày", "còn thời hạn"], articles: [30, 31], exactArticles: true}],
  },
  {
    name: "Ngưỡng biểu quyết theo số người được lấy ý kiến đình công",
    turns: [{question: "Doanh nghiệp có 100 người lao động. Khi lấy ý kiến đình công của 10 thành viên ban lãnh đạo các tổ chức đại diện tham gia thương lượng, cần bao nhiêu người đồng ý?",
      phrases: ["trên 50% số người được lấy ý kiến", "6 người", "quyết định đình công bằng văn bản"],
      articles: [201, 202], exactArticles: true}],
  },
  {
    name: "Bất đồng khi chọn Trưởng Ban trọng tài",
    turns: [{question: "Hai trọng tài viên không thống nhất được người làm Trưởng Ban trọng tài, ai chọn?",
      phrases: ["Chủ tịch Hội đồng trọng tài lao động", "một trọng tài viên khác", "khoản 2 Điều 102"],
      forbidden: ["Chủ tịch Ủy ban nhân dân", "thongtinchinhphu@"], articles: [185, 102], exactArticles: true}],
  },
  {
    name: "Khởi kiện khi đã yêu cầu trọng tài lao động",
    turns: [{question: "Khi các bên đã yêu cầu Hội đồng trọng tài lao động giải quyết tranh chấp, các bên có được đồng thời khởi kiện ra Tòa án hay không?",
      phrases: ["07 ngày làm việc", "30 ngày", "một bên không thi hành", "tập thể về lợi ích"],
      articles: [189, 193, 195, 197], exactArticles: true}],
  },
];

async function verifyTurn(page, turn, index) {
  const started = performance.now();
  const result = {question: turn.question, turn: index + 1};
  try {
    if (turn.card) {
      await page.locator("button.home-topic-card").filter({hasText: turn.question}).click({timeout: 45_000});
    } else {
      const composer = page.locator("form.composer textarea:visible");
      await composer.fill(turn.question, {timeout: 45_000});
      await composer.press("Enter");
    }
    const message = page.locator("article.assistant-message:not(.is-streaming)").nth(index);
    const answer = message.locator(".answer-markdown");
    await answer.waitFor({timeout: 240_000});
    result.answer = await answer.innerText();
    result.citations = await message.locator(".citation").allTextContents();
    const body = result.answer.toLocaleLowerCase("vi");
    result.missing_phrases = turn.phrases.filter(phrase => !body.includes(phrase.toLocaleLowerCase("vi")));
    result.forbidden_phrases = (turn.forbidden || []).filter(phrase => body.includes(phrase.toLocaleLowerCase("vi")));
    result.missing_articles = turn.articles.filter(article =>
      !result.citations.some(citation => new RegExp("Điều " + article + "(?![0-9])", "i").test(citation)));
    if (turn.exactArticles) {
      const shown = result.citations.map(citation => Number(/^Điều\s+(\d+)/i.exec(citation.trim())?.[1]));
      result.missing_articles = turn.articles.filter(article => !shown.includes(article));
      result.unexpected_articles = shown.filter(article => !turn.articles.includes(article));
    }
    if (turn.citationLabels) {
      const shown = result.citations.map(text => text.split(/Căn cứ cho ý|\n/)[0].trim());
      result.citation_labels_match = JSON.stringify(shown) === JSON.stringify(turn.citationLabels);
    }
    const asked = turn.question.toLocaleLowerCase("vi");
    // A short clarification reply such as “Phép năm” can recur inside a valid sentence.
    result.repeated_question = asked.endsWith("?") ? body.includes(asked) :
      body.split(/\n+/).some(line => line.trim().replace(/[?!.]+$/, "") === asked);
    if (turn.headings) {
      result.headings = await answer.getByRole("heading").allTextContents();
      result.headings_match = JSON.stringify(result.headings) === JSON.stringify(turn.headings);
    }
    if (turn.heading) result.heading_present = await answer.getByText(turn.heading, {exact: true}).count() > 0;
    result.passed = result.missing_phrases.length === 0 && result.forbidden_phrases.length === 0 && result.missing_articles.length === 0 &&
      !result.unexpected_articles?.length && result.citation_labels_match !== false &&
      !result.repeated_question && result.heading_present !== false && result.headings_match !== false &&
      !body.includes("không thuộc phạm vi") && !body.includes("cách đọc và áp dụng");
  } catch (error) {
    result.passed = false;
    result.error = error.message;
  }
  result.seconds = Number(((performance.now() - started) / 1000).toFixed(2));
  return result;
}

async function main() {
  const [url = "http://127.0.0.1:8501/", output] = process.argv.slice(2);
  const parsed = new URL(url);
  if (!["localhost", "127.0.0.1", "[::1]"].includes(parsed.hostname)) {
    throw new Error("This suite uses the local demo application.");
  }
  const results = [];
  const browser = await chromium.launch({headless: true, channel: "chrome"});
  try {
    for (const conversation of conversations) {
      const page = await browser.newPage();
      await page.goto(url);
      for (const [index, turn] of conversation.turns.entries()) {
        const result = await verifyTurn(page, turn, index);
        results.push({name: conversation.name, ...result});
        console.log(result.passed ? "PASS" : "FAIL", conversation.name, index + 1, result.seconds, "s");
      }
      await page.close();
    }
  } finally {
    await browser.close();
    if (output) await fs.writeFile(output, JSON.stringify(results, null, 2) + "\n", "utf8");
  }
  const passed = results.filter(result => result.passed).length;
  console.log(passed + "/" + results.length);
  if (passed !== conversations.reduce((sum, c) => sum + c.turns.length, 0)) process.exitCode = 1;
}

main().catch(error => { console.error(error.message); process.exitCode = 1; });

