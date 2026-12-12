#import "ezexam/ezexam.typ": EXAM, choices, circ-num, exam-info, question, setup, title

#show: setup.with(
    mode: EXAM,
    resume: false,
    heading-top: 0em,
    heading-bottom: .4em,
    line-spacing: .65em,
    par-spacing: .65em,
    enum-spacing: .65em,
    list-spacing: .65em,
    enum-numbering: circ-num(1),
)
#set par(justify: true)
#let inline-enum = context v(-par.spacing - measure[0].height)
#let Title = [2024 级计科#underline[神经网络与深度学习]期末]
#let author = "arshtyi"
#let date = datetime.today()
#set document(title: Title, date: date, author: author)
#title(Title)
#exam-info(info: (
    班级: "24 智能",
    教师: "张兆榕",
    时间: datetime(year: 2027, month: 1, day: 5).display("[year].[month].[day]"),
    源码: link("https://github.com/arshtyi/SDU-Neural-Networks-And-Deep-Learning", "link"),
))
