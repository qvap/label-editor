use crate::settings::{self, BatchSettings};
use crate::ui::{Ui, col, confirm, error, field, row, spin, text};
use anyhow::{Context, Result, ensure};
use gtk::{glib, prelude::*};
use label_editor::{batch::Batch, inference::EngineCache, media::Decoder, model::*};
use std::{
    path::PathBuf,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

enum Outcome {
    Region(Rect, Vec<Detection>, Target, bool),
    Masks(Vec<(u64, usize, Rect)>),
    Batch(Annotations, PathBuf, bool),
}
struct Work {
    cancel: Arc<AtomicBool>,
    progress: mpsc::Sender<(usize, usize)>,
}
impl Work {
    fn report(&self, i: usize, n: usize) -> Result<()> {
        ensure!(!self.cancel.load(Ordering::Relaxed), "Остановлено");
        self.progress.send((i, n))?;
        Ok(())
    }
}
impl Ui {
    fn options(&self) -> Batch {
        let mut b = Batch::default();
        let o = &mut b.detector;
        o.model = self.presets.borrow()[self.models.selected() as usize]
            .path
            .clone();
        o.classes = self.detector_classes.text().trim().to_owned();
        o.conf = self.conf.value();
        o.imgsz = self.imgsz.value_as_int() as u32;
        o.device = self.settings.borrow().device.clone();
        b
    }
    fn start_job(
        self: &Rc<Self>,
        msg: &str,
        job: impl FnOnce(Work, &mut EngineCache) -> Result<Outcome> + Send + 'static,
    ) {
        self.pause();
        self.view.borrow_mut().cancel();
        let cancel = Arc::new(AtomicBool::new(false));
        self.cancel.replace(Some(cancel.clone()));
        self.status.set_text(msg);
        self.progress.set_fraction(0.);
        self.refresh(false);
        let (progress, rx) = mpsc::channel();
        let start = Instant::now();
        if let Some(timer) = self.unload_timer.take() {
            timer.remove();
        }
        let mut cache = self.engine.take();
        let task = std::thread::spawn(move || {
            let result = job(Work { cancel, progress }, &mut cache);
            if result.is_err() {
                cache = EngineCache::default();
            }
            (result, cache)
        });
        let mut task = Some(task);
        let ui = self.clone();
        let msg = msg.to_owned();
        glib::timeout_add_local(Duration::from_millis(80), move || {
            if let Some((i, n)) = rx.try_iter().last() {
                let ratio = i as f64 / n.max(1) as f64;
                ui.progress.set_fraction(ratio);
                if i > 0 {
                    let eta = start.elapsed().as_secs_f64() * (1. - ratio) / ratio;
                    ui.status.set_text(&format!(
                        "{msg}  ·  {:.0}%  ·  осталось {:.0} с",
                        ratio * 100.,
                        eta
                    ));
                }
            }
            if !task.as_ref().unwrap().is_finished() {
                return glib::ControlFlow::Continue;
            }
            let (result, cache) = task.take().unwrap().join().unwrap_or_else(|_| {
                (
                    Err(anyhow::anyhow!("Ошибка фоновой операции")),
                    EngineCache::default(),
                )
            });
            ui.engine.replace(cache);
            if result.is_ok() {
                let weak = Rc::downgrade(&ui);
                let timer = glib::timeout_add_local_once(Duration::from_secs(300), move || {
                    if let Some(ui) = weak.upgrade() {
                        ui.unload_timer.take();
                        let cache = ui.engine.take();
                        std::thread::spawn(move || drop(cache));
                    }
                });
                ui.unload_timer.replace(Some(timer));
            }
            let cancelled = ui.cancel.take().unwrap().load(Ordering::Relaxed);
            ui.status.set_text(if cancelled {
                "Остановлено"
            } else {
                "Готово"
            });
            match result {
                Ok(Outcome::Region(roi, found, target, replace)) if !cancelled => {
                    ui.status.set_text(&format!("Найдено: {}", found.len()));
                    ui.edit(|a, f, s| a.detect(f, roi, found, target, replace, *s));
                }
                Ok(Outcome::Masks(changes)) => {
                    ui.status.set_text(&format!(
                        "{}Уточнено боксов: {}",
                        if cancelled {
                            "Остановлено. "
                        } else {
                            ""
                        },
                        changes.len()
                    ));
                    ui.edit(|a, _, _| {
                        for (id, f, rect) in changes {
                            if let Some(b) = a.tracks.get_mut(&id).and_then(|t| t.boxes.get_mut(&f))
                            {
                                b.rect = rect;
                                b.interpolated = false;
                            }
                        }
                    });
                }
                Ok(Outcome::Batch(data, out, load)) => {
                    ui.status.set_text(&format!("Сохранено: {}", out.display()));
                    if load && !cancelled {
                        ui.new_class.set_selected(gtk::INVALID_LIST_POSITION);
                        ui.doc.borrow_mut().as_mut().unwrap().replace(data, out);
                    }
                }
                Err(e) if !cancelled => {
                    ui.status.set_text("Ошибка обработки");
                    error(&ui.window, format!("{e:#}"));
                }
                _ => {}
            }
            ui.refresh(true);
            glib::ControlFlow::Break
        });
    }
    pub fn detect(self: &Rc<Self>, roi: Rect, target: Target) {
        let (m, f, pixels) = {
            let doc = self.doc.borrow();
            let d = doc.as_ref().unwrap();
            (d.media.clone(), d.current.frame, d.current_pixels())
        };
        let opts = self.options().detector;
        let replace = self.replace.is_active();
        self.start_job("Распознавание YOLO…", move |_, cache| {
            let img = match pixels {
                Some(read) => read(),
                None => Decoder::new(&m).frame(f)?,
            };
            let engine = cache.detector(&opts)?;
            Ok(Outcome::Region(
                roi,
                engine.region(img, &opts, roi)?,
                target,
                replace,
            ))
        });
    }
    pub fn refine(self: &Rc<Self>) {
        let doc = self.doc.borrow();
        let d = doc.as_ref().unwrap();
        let m = d.media.clone();
        let mut tasks = std::collections::BTreeMap::new();
        if m.video && self.all.is_active() {
            for (&id, t) in &d.current.data.tracks {
                for (&f, a) in &t.boxes {
                    tasks.entry(f).or_insert_with(Vec::new).push((id, a.rect));
                }
            }
        } else if let (Some(id), Some(a)) = (d.current.selected, d.selected_box()) {
            tasks.insert(d.current.frame, vec![(id, a.rect)]);
        }
        if tasks.is_empty() {
            self.status.set_text("Выберите бокс на текущем кадре");
            return;
        }
        let current = d.current.frame;
        let pixels = (tasks.len() == 1).then(|| d.current_pixels()).flatten();
        drop(doc);
        let settings = self.settings.borrow().clone();
        self.start_job("Уточнение SAM…", move |work, cache| {
            let total = tasks.len();
            let tasks = std::sync::Mutex::new(tasks.into_iter());
            let done = std::sync::atomic::AtomicUsize::new(0);
            let worker =
                |device: &str, cache: &mut EngineCache| -> Result<Vec<(u64, usize, Rect)>> {
                    let mut decoder = Decoder::new(&m);
                    let engine = cache.mask(&settings.mask, device)?;
                    let mut changes = vec![];
                    loop {
                        let Some((frame, boxes)) = tasks.lock().unwrap().next() else {
                            break;
                        };
                        if work.cancel.load(Ordering::Relaxed) {
                            break;
                        }
                        let img = match &pixels {
                            Some(read) if frame == current => read(),
                            _ => decoder.frame(frame)?,
                        };
                        for (id, rect) in boxes {
                            if work.cancel.load(Ordering::Relaxed) {
                                break;
                            }
                            if let Some(r) = engine.refine(&img, rect)?
                                && r != rect
                            {
                                changes.push((id, frame, r));
                            }
                        }
                        let _ = work.report(done.fetch_add(1, Ordering::Relaxed) + 1, total);
                    }
                    Ok(changes)
                };
            let changes = if settings.device == "GPU + CPU" && total > 1 {
                std::thread::scope(|scope| -> Result<_> {
                    let cpu = scope.spawn(|| worker("CPU", &mut EngineCache::default()));
                    let mut changes = worker("GPU", cache)?;
                    changes.extend(cpu.join().ok().context("Ошибка CPU")??);
                    Ok(changes)
                })?
            } else {
                worker(&settings.device, cache)?
            };
            Ok(Outcome::Masks(changes))
        });
    }
    pub fn batch_dialog(self: &Rc<Self>) {
        let doc = self.doc.borrow();
        let d = doc.as_ref().unwrap();
        let m = d.media.clone();
        let dirty = d.dirty();
        drop(doc);
        let opts = self.options();
        let dialog = gtk::Window::builder()
            .transient_for(&self.window)
            .modal(true)
            .title("Разметить всё видео")
            .default_width(550)
            .build();
        let body = col();
        body.add_css_class("panel");
        dialog.set_child(Some(&body));
        let presets = Rc::new(settings::presets());
        let names = presets.iter().map(|p| p.name.as_str()).collect::<Vec<_>>();
        let model = gtk::DropDown::from_strings(&names);
        let saved = self.settings.borrow().batch.clone();
        let saved = saved
            .as_ref()
            .filter(|s| presets.iter().any(|p| p.path == s.model));
        let selected = saved.map_or(&opts.detector.model, |s| &s.model);
        model.set_selected(
            presets
                .iter()
                .position(|p| &p.path == selected)
                .unwrap_or(2) as u32,
        );
        let classes = field(saved.map_or(&opts.detector.classes, |s| &s.classes), 24);
        let conf = spin(0., 1., 0.01, saved.map_or(opts.detector.conf, |s| s.conf));
        let size = spin(
            32.,
            16384.,
            32.,
            saved.map_or(opts.detector.imgsz, |s| s.imgsz) as f64,
        );
        let stride = spin(1., 500., 1., saved.map_or(1, |s| s.stride) as f64);
        let batch = spin(1., 256., 1., saved.map_or(4, |s| s.batch_size) as f64);
        let input = m.path.clone();
        let name = m.name();
        let suggested = move |model: &str, step: i32| {
            let stem = std::path::Path::new(model)
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy();
            input
                .with_file_name(format!("{name}_autolabel_{stem}_stride{step}"))
                .display()
                .to_string()
        };
        let default_path = suggested(selected, stride.value_as_int());
        let out = field(&default_path, 44);
        if let Some((source, path)) = saved.and_then(|s| s.output.as_ref())
            && *source == m.path
        {
            out.set_text(&path.to_string_lossy());
        }
        for (name, widget) in [
            ("Модель", model.upcast_ref::<gtk::Widget>()),
            ("Классы", classes.upcast_ref()),
            ("Порог", conf.upcast_ref()),
            ("Размер", size.upcast_ref()),
            ("Шаг кадров", stride.upcast_ref()),
            ("Батч", batch.upcast_ref()),
            ("Папка", out.upcast_ref()),
        ] {
            let line = row();
            let l = text(name);
            l.set_width_chars(12);
            line.append(&l);
            line.append(widget);
            body.append(&line);
        }
        let previous = Rc::new(std::cell::RefCell::new(default_path));
        let folder = out.clone();
        let previous_path = previous.clone();
        let update = move |path: String| {
            if folder.text().as_str() == *previous_path.borrow() {
                folder.set_text(&path);
            }
            previous_path.replace(path);
        };
        {
            let presets = presets.clone();
            let (conf, size, classes) = (conf.clone(), size.clone(), classes.clone());
            let step = stride.clone();
            let (update, suggested) = (update.clone(), suggested.clone());
            model.connect_selected_notify(move |c| {
                let p = &presets[c.selected() as usize];
                p.apply(&conf, &size, &classes);
                update(suggested(&p.path, step.value_as_int()));
            });
        }
        {
            let mdl = model.downgrade();
            let presets = presets.clone();
            stride.connect_value_changed(move |s| {
                if let Some(mdl) = mdl.upgrade() {
                    update(suggested(
                        &presets[mdl.selected() as usize].path,
                        s.value_as_int(),
                    ));
                }
            });
        }
        let filter = gtk::CheckButton::with_label("Фильтр фона");
        filter.set_active(saved.is_some_and(|s| s.background_filter));
        let load = gtk::CheckButton::with_label("Загрузить результат в редактор");
        load.set_active(saved.is_none_or(|s| s.load));
        body.append(&filter);
        body.append(&load);
        let go = gtk::Button::with_label("Запустить");
        go.add_css_class("suggested-action");
        body.append(&go);
        let ui = self.clone();
        let source = m.path.clone();
        let output = out.clone();
        let values = move || {
            let path = output.text().trim().to_owned();
            BatchSettings {
                model: presets[model.selected() as usize].path.clone(),
                classes: classes.text().trim().into(),
                imgsz: size.value_as_int() as u32,
                conf: conf.value(),
                stride: stride.value_as_int() as usize,
                batch_size: batch.value_as_int() as usize,
                background_filter: filter.is_active(),
                load: load.is_active(),
                output: (!path.is_empty() && path != *previous.borrow())
                    .then(|| (source.clone(), path.into())),
            }
        };
        let collect = values.clone();
        dialog.connect_close_request(move |_| {
            let mut settings = ui.settings.borrow_mut();
            settings.batch = Some(collect());
            if let Err(e) = settings.save() {
                error(&ui.window, e);
            }
            glib::Propagation::Proceed
        });
        let ui = self.clone();
        let win = dialog.downgrade();
        go.connect_clicked(move |_| {
            let out = PathBuf::from(out.text().trim());
            let Some(win) = win.upgrade() else { return };
            let saved = values();
            win.close();
            let mut opts = opts.clone();
            opts.detector.model = saved.model;
            opts.detector.classes = saved.classes;
            opts.detector.imgsz = saved.imgsz;
            opts.detector.conf = saved.conf;
            opts.tracking.stride = saved.stride;
            opts.tracking.batch_size = saved.batch_size;
            opts.tracking.background_filter = saved.background_filter;
            let load = saved.load;
            let m = m.clone();
            let ui = ui.clone();
            let parent = ui.window.clone();
            let run = move || {
                ui.start_job("Авторазметка…", move |work, cache| {
                    let data = opts.run_cached(&m, &out, |i, n| work.report(i, n), cache)?;
                    Ok(Outcome::Batch(data, out, load))
                })
            };
            if load && dirty {
                confirm(
                    &parent,
                    "Загрузка результата заменит несохранённые изменения. Продолжить?",
                    run,
                );
            } else {
                run();
            }
        });
        dialog.present();
    }
}
