//! `graft vars`: the variables of Preferences > Variables from the command line. A secret's value is read
//! from standard input, never from the command line, and never printed.

use crate::{
    cli::VarsCmd,
    engine,
    exit::{self, CliError, CliResult},
};
use graft_core::Variables;
use std::io::BufRead;

fn err(e: graft_core::VariableError) -> CliError {
    CliError::failed(e.to_string())
}

pub fn run(cmd: VarsCmd) -> CliResult {
    let vars = Variables::for_config(&engine::load_config()?);
    match cmd {
        VarsCmd::List { json } => {
            let list = vars.list().map_err(err)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&list).unwrap_or_default()
                );
            } else if list.is_empty() {
                println!("no variables (graft vars set NAME VALUE)");
            } else {
                for v in list {
                    match (v.secret, v.set) {
                        (false, _) => println!("{}={}", v.name, v.value.unwrap_or_default()),
                        (true, true) => {
                            println!("{} (secret, only to {})", v.name, v.send_to.join(", "))
                        }
                        (true, false) => println!("{} (secret, not set)", v.name),
                    }
                }
            }
        }
        VarsCmd::Set {
            name,
            value,
            secret,
            send_to,
        } => {
            if secret {
                if std::io::IsTerminal::is_terminal(&std::io::stdin()) {
                    eprintln!("the value of {name} (one line, Enter to keep the saved one):");
                }
                let mut line = String::new();
                std::io::stdin().lock().read_line(&mut line)?;
                let line = line.trim_end_matches(['\r', '\n']);
                vars.set_secret(&name, (!line.is_empty()).then_some(line), &send_to)
                    .map_err(err)?;
                println!("{name} saved (secret, only to {})", send_to.join(", "));
            } else {
                vars.set_plain(&name, value.as_deref().unwrap_or_default())
                    .map_err(err)?;
                println!("{name} saved");
            }
        }
        VarsCmd::Remove { name } => {
            if !vars.delete(&name).map_err(err)? {
                return Err(CliError::new(
                    exit::INVALID,
                    format!("no variable named {name}"),
                ));
            }
            println!("{name} deleted");
        }
    }
    Ok(exit::OK)
}
